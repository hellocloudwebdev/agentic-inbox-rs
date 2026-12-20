//! Argument validation, recipient parsing, and folder allowlisting for tools.

use serde_json::Value;

use crate::{
    error::{Error, Result},
    pipeline::is_valid_email_address,
};

const VALID_FOLDERS: [&str; 6] = ["inbox", "sent", "draft", "archive", "trash", "spam"];

pub(crate) fn normalize_folder(folder: &str) -> Result<String> {
    let lower = folder.trim().to_ascii_lowercase();
    if VALID_FOLDERS.contains(&lower.as_str()) {
        Ok(lower)
    } else {
        Err(Error::invalid_arg(format!(
            "invalid folder '{folder}'; expected one of: {}",
            VALID_FOLDERS.join(", ")
        )))
    }
}

/// Strictly parse a single recipient address and return its normalized bare
/// form. Accepts `"user@example.com"` or `"Display Name <user@example.com>"`
/// only when there are no commas, semicolons, control characters, multiple
/// angle brackets, or `@` symbols hiding in the display name.
pub(crate) fn parse_single_recipient(value: &str) -> Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|c| c.is_control() || matches!(c, ',' | ';' | '\r' | '\n'))
    {
        return Err(Error::invalid_arg(
            "recipient must be a single valid email address",
        ));
    }
    let bare = if let (Some(lt), Some(gt)) = (trimmed.find('<'), trimmed.find('>')) {
        // Reject multiple angle brackets or trailing text after `>`.
        if trimmed.rfind('<') != Some(lt)
            || trimmed.rfind('>') != Some(gt)
            || lt >= gt
            || !trimmed[gt + 1..].trim().is_empty()
        {
            return Err(Error::invalid_arg(
                "recipient must be a single valid email address",
            ));
        }
        let display = trimmed[..lt].trim();
        if display.contains('@') {
            return Err(Error::invalid_arg(
                "recipient display name must not contain '@'",
            ));
        }
        trimmed[lt + 1..gt].trim()
    } else {
        if trimmed.contains('<') || trimmed.contains('>') {
            return Err(Error::invalid_arg(
                "recipient must be a single valid email address",
            ));
        }
        trimmed
    };
    let normalized = bare.to_ascii_lowercase();
    if !is_valid_email_address(&normalized) {
        return Err(Error::invalid_arg(format!(
            "invalid recipient email address: '{value}'"
        )));
    }
    Ok(normalized)
}

pub(crate) fn same_email_address(a_bare: &str, b_raw: &str) -> bool {
    parse_single_recipient(b_raw)
        .map(|b_bare| a_bare == b_bare)
        .unwrap_or(false)
}

pub(crate) fn str_arg(args: &Value, key: &str, default: &str) -> String {
    args.get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_string()
}

pub(crate) fn num_arg(args: &Value, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(Value::as_i64)
        .map(|n| n.max(0) as usize)
        .unwrap_or(default)
}

pub(crate) fn validate_args(schema: &Value, args: &Value) -> Result<()> {
    let Some(object) = args.as_object() else {
        return Err(Error::invalid_arg("tool arguments must be a JSON object"));
    };
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !object.contains_key(key) {
                return Err(Error::invalid_arg(format!(
                    "missing required argument: {key}"
                )));
            }
        }
    }
    if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
        for (key, value) in object {
            let Some(prop) = properties.get(key) else {
                continue;
            };
            if let Some(kind) = prop.get("type").and_then(Value::as_str) {
                let valid = match kind {
                    "string" => value.is_string(),
                    "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
                    "number" => value.is_number(),
                    "boolean" => value.is_boolean(),
                    _ => true,
                };
                if !valid {
                    return Err(Error::invalid_arg(format!(
                        "argument '{key}' must be {kind}"
                    )));
                }
            }
            if let Some(n) = value.as_i64() {
                if let Some(min) = prop.get("minimum").and_then(Value::as_i64) {
                    if n < min {
                        return Err(Error::invalid_arg(format!(
                            "argument '{key}' must be >= {min}"
                        )));
                    }
                }
                if let Some(max) = prop.get("maximum").and_then(Value::as_i64) {
                    if n > max {
                        return Err(Error::invalid_arg(format!(
                            "argument '{key}' must be <= {max}"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}
