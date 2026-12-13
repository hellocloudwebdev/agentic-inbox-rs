//! Secret handling.
//!
//! The original stored provider keys as AES-GCM ciphertext (base64 of
//! `iv || ciphertext`) in Postgres and decrypted them per request. This module
//! keeps wire compatibility with that format while adding two things the
//! original lacked: a `SecretString` wrapper that never prints its value in
//! `Debug`/`Display` and zeroizes its buffer on drop, and an explicit
//! [`ApiKeyMaterial`] enum so plaintext keys can only exist in test/dev config.

use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop};

/// A string that refuses to reveal itself in logs and erases its bytes on drop.
///
/// Use [`SecretString::expose`] only at the exact point a credential is needed
/// (e.g. building an HTTP header). Never format this type into a log message.
#[derive(Default, Clone, Zeroize, ZeroizeOnDrop)]
pub struct SecretString(String);

impl SecretString {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Explicit, deliberate exposure of the secret.
    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl std::fmt::Debug for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

impl std::fmt::Display for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl<'de> Deserialize<'de> for SecretString {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        String::deserialize(deserializer).map(Self)
    }
}

impl Serialize for SecretString {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // Serializing a secret is a deliberate act; serializing it as
        // "[REDACTED]" avoids accidental leaks via config dumps while still
        // allowing logs/audits to show that a key was set.
        serializer.serialize_str("[REDACTED]")
    }
}

/// How a provider credential is stored in configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ApiKeyMaterial {
    /// Plaintext key. Intended for tests/local development only.
    Plaintext { key: SecretString },
    /// AES-256-GCM ciphertext, base64(`12-byte IV || ciphertext`), compatible
    /// with `workers/lib/llm/crypto.ts` in the original project.
    Encrypted { ciphertext: SecretString },
}

impl Serialize for ApiKeyMaterial {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        // Serializing must not destroy stored ciphertext, but a plaintext key
        // must never be written to a settings document.
        let mut state = serializer.serialize_struct("ApiKeyMaterial", 2)?;
        match self {
            Self::Plaintext { key } => {
                state.serialize_field("kind", "plaintext")?;
                state.serialize_field("key", key)?;
            }
            Self::Encrypted { ciphertext } => {
                state.serialize_field("kind", "encrypted")?;
                state.serialize_field("ciphertext", ciphertext.expose())?;
            }
        }
        state.end()
    }
}

impl ApiKeyMaterial {
    pub fn plaintext(key: impl Into<String>) -> Self {
        Self::Plaintext {
            key: SecretString::new(key),
        }
    }

    /// Resolve to the usable key. `encryption_key` may be hex (64 chars) or
    /// base64, matching the original implementation.
    pub fn resolve(&self, encryption_key: &SecretString) -> crate::error::Result<SecretString> {
        match self {
            Self::Plaintext { key } => Ok(key.clone()),
            Self::Encrypted { ciphertext } => decrypt_aes_gcm(ciphertext.expose(), encryption_key),
        }
    }
}

fn decode_key(secret: &str) -> crate::error::Result<Vec<u8>> {
    let raw = secret.trim();
    let bytes = if raw.len() == 64 && raw.chars().all(|c| c.is_ascii_hexdigit()) {
        (0..raw.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&raw[i..i + 2], 16))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| crate::error::Error::Config(format!("invalid hex encryption key: {e}")))?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(raw)
            .map_err(|e| {
                crate::error::Error::Config(format!("invalid base64 encryption key: {e}"))
            })?
    };
    if ![16, 24, 32].contains(&bytes.len()) {
        return Err(crate::error::Error::Config(
            "encryption key must be 128, 192 or 256 bits".into(),
        ));
    }
    Ok(bytes)
}

/// Encrypt a secret into the original project's wire format.
pub fn encrypt_aes_gcm(
    plaintext: &str,
    encryption_key: &SecretString,
) -> crate::error::Result<SecretString> {
    let key = decode_key(encryption_key.expose())?;
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|e| crate::error::Error::Config(format!("cipher init failed: {e}")))?;
    let mut iv_bytes = [0u8; 12];
    rand::Rng::fill(&mut rand::rng(), &mut iv_bytes);
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&iv_bytes), plaintext.as_bytes())
        .map_err(|e| crate::error::Error::Config(format!("encryption failed: {e}")))?;
    let mut combined = Vec::with_capacity(12 + ciphertext.len());
    combined.extend_from_slice(&iv_bytes);
    combined.extend_from_slice(&ciphertext);
    Ok(SecretString::new(
        base64::engine::general_purpose::STANDARD.encode(combined),
    ))
}

fn decrypt_aes_gcm(
    encoded: &str,
    encryption_key: &SecretString,
) -> crate::error::Result<SecretString> {
    let key = decode_key(encryption_key.expose())?;
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|e| crate::error::Error::Config(format!("cipher init failed: {e}")))?;
    let combined = base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .map_err(|e| crate::error::Error::Config(format!("invalid encrypted credential: {e}")))?;
    if combined.len() < 29 {
        return Err(crate::error::Error::Config(
            "encrypted credential is too short".into(),
        ));
    }
    let plaintext = cipher
        .decrypt(Nonce::from_slice(&combined[..12]), &combined[12..])
        .map_err(|_| crate::error::Error::Config("credential decryption failed".into()))?;
    Ok(SecretString::new(String::from_utf8(plaintext).map_err(
        |e| crate::error::Error::Config(format!("credential is not UTF-8: {e}")),
    )?))
}

/// Generate a random 256-bit key in the hex format accepted by the original.
pub fn generate_encryption_key_hex() -> String {
    let mut bytes = [0u8; 32];
    rand::Rng::fill(&mut rand::rng(), &mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_never_prints_its_value() {
        let s = SecretString::new("sk-super-secret-123");
        assert_eq!(format!("{s:?}"), "SecretString([REDACTED])");
        assert_eq!(format!("{s}"), "[REDACTED]");
        assert_eq!(serde_json::to_string(&s).unwrap(), "\"[REDACTED]\"");
    }

    #[test]
    fn encrypted_key_round_trips_and_matches_format() {
        let key = SecretString::new(generate_encryption_key_hex());
        let enc = encrypt_aes_gcm("sk-test-key", &key).unwrap();
        assert_ne!(enc.expose(), "sk-test-key");
        let material = ApiKeyMaterial::Encrypted { ciphertext: enc };
        let resolved = material.resolve(&key).unwrap();
        assert_eq!(resolved.expose(), "sk-test-key");
    }

    #[test]
    fn encrypted_key_rejects_wrong_key() {
        let key = SecretString::new(generate_encryption_key_hex());
        let wrong = SecretString::new(generate_encryption_key_hex());
        let enc = encrypt_aes_gcm("secret", &key).unwrap();
        let material = ApiKeyMaterial::Encrypted { ciphertext: enc };
        assert!(material.resolve(&wrong).is_err());
    }

    #[test]
    fn encrypted_material_round_trips_through_json() {
        let key = SecretString::new(generate_encryption_key_hex());
        let ciphertext = encrypt_aes_gcm("sk-live-secret", &key).unwrap();
        let material = ApiKeyMaterial::Encrypted {
            ciphertext: ciphertext.clone(),
        };

        let json = serde_json::to_value(&material).unwrap();
        assert_eq!(json["kind"], "encrypted");
        assert_eq!(json["ciphertext"], ciphertext.expose());

        let restored: ApiKeyMaterial = serde_json::from_value(json).unwrap();
        assert_eq!(restored.resolve(&key).unwrap().expose(), "sk-live-secret");
    }

    #[test]
    fn plaintext_material_is_redacted_when_serialized() {
        let material = ApiKeyMaterial::plaintext("sk-should-not-be-written");
        let json = serde_json::to_value(&material).unwrap();
        assert_eq!(json["kind"], "plaintext");
        assert_eq!(json["key"], "[REDACTED]");
    }
}
