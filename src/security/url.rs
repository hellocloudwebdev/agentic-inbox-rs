//! SSRF-safe provider URL validation.
//!
//! The original checked the hostname string for private IPv4 ranges and local
//! suffixes, but never resolved DNS names and did not govern redirects. A
//! provider URL is attacker-influenced configuration (set from Settings), so
//! this module validates both the literal and every resolved address, and the
//! HTTP transport is configured with `redirect::none()`.

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
};

use async_trait::async_trait;
use url::Url;

use crate::error::{Error, Result};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UrlPolicy {
    /// Only for local development/tests. Permits loopback (`127.0.0.0/8`, `::1`,
    /// `localhost`) without opening private LAN or cloud metadata ranges.
    pub allow_loopback: bool,
    /// Only for explicit private/VPC deployments. Permits RFC1918, ULA, link-local
    /// and other special-use ranges in addition to loopback.
    pub allow_private_networks: bool,
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait DnsResolver: Send + Sync + std::fmt::Debug {
    async fn resolve(&self, host: &str) -> Result<Vec<IpAddr>>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TokioDnsResolver;

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl DnsResolver for TokioDnsResolver {
    #[cfg(not(target_arch = "wasm32"))]
    async fn resolve(&self, host: &str) -> Result<Vec<IpAddr>> {
        use tokio::net::lookup_host;
        let mut out = Vec::new();
        let stream = lookup_host((host, 443))
            .await
            .map_err(|e| Error::Config(format!("DNS lookup failed for provider host: {e}")))?;
        for addr in stream {
            out.push(addr.ip());
        }
        Ok(out)
    }

    #[cfg(target_arch = "wasm32")]
    async fn resolve(&self, _host: &str) -> Result<Vec<IpAddr>> {
        // Cloudflare Workers exposes no raw DNS lookup socket; literal IPs and
        // private host suffixes are still rejected by validate_provider_url.
        Ok(Vec::new())
    }
}

#[derive(Debug, Clone, Default)]
pub struct StaticDnsResolver {
    entries: HashMap<String, Vec<IpAddr>>,
}

impl StaticDnsResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, host: impl Into<String>, ips: Vec<IpAddr>) -> Self {
        let key = host.into().trim_end_matches('.').to_ascii_lowercase();
        self.entries.insert(key, ips);
        self
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl DnsResolver for StaticDnsResolver {
    async fn resolve(&self, host: &str) -> Result<Vec<IpAddr>> {
        let key = host.trim_end_matches('.').to_ascii_lowercase();
        Ok(self.entries.get(&key).cloned().unwrap_or_default())
    }
}

fn is_special_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_documentation()
        // 100.64.0.0/10 (CGNAT)
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        // 198.18.0.0/15 (benchmarking)
        || (o[0] == 198 && (18..=19).contains(&o[1]))
        // 192.0.0.0/24 and 240.0.0.0/4 are reserved.
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || o[0] >= 240
        || o[0] == 0
        || o[0] >= 224
}

fn is_special_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() || ip.is_unicast_link_local() {
        return true;
    }
    // 2001:db8::/32 and 3fff::/20 are documentation-only ranges. `Ipv6Addr`
    // does not expose a stable `is_documentation` helper.
    let segments = ip.segments();
    if (segments[0] == 0x2001 && segments[1] == 0x0db8)
        || (segments[0] == 0x3fff && (segments[1] & 0xf000) == 0)
    {
        return true;
    }
    // Discard-only 0100::/64, Teredo 2001::/32, 6to4 2002::/16,
    // NAT64 64:ff9b::/96 and 64:ff9b:1::/48, and deprecated site-local fec0::/10.
    if (segments[0] == 0x0100 && segments[1] == 0 && segments[2] == 0 && segments[3] == 0)
        || (segments[0] == 0x2001 && segments[1] == 0)
        || segments[0] == 0x2002
        || (segments[0] == 0x0064
            && segments[1] == 0xff9b
            && ((segments[2] == 0 && segments[3] == 0 && segments[4] == 0 && segments[5] == 0)
                || segments[2] == 0x0001))
        || (segments[0] & 0xffc0) == 0xfec0
    {
        return true;
    }
    // Unique local addresses fc00::/7.
    let first = segments[0] >> 8;
    if (0xfc..=0xfd).contains(&first) {
        return true;
    }
    // IPv4-mapped/compatible addresses inherit the IPv4 restrictions.
    match ip.to_ipv4() {
        Some(v4) => is_special_ipv4(v4),
        None => false,
    }
}

pub fn is_special_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_special_ipv4(v4),
        IpAddr::V6(v6) => is_special_ipv6(v6),
    }
}

fn is_allowed_ip(ip: IpAddr, policy: &UrlPolicy) -> bool {
    if !is_special_address(ip) {
        return true;
    }
    if policy.allow_private_networks {
        return true;
    }
    policy.allow_loopback && ip.is_loopback()
}

/// Validate, resolve and normalise a provider base URL (no trailing slash).
/// Returns the resolved addresses so callers can pin them on the HTTP client
/// and prevent DNS-rebinding TOCTOU windows.
pub async fn validate_and_resolve_provider_url(
    input: &str,
    policy: &UrlPolicy,
    resolver: &dyn DnsResolver,
) -> Result<(Url, Vec<IpAddr>)> {
    let mut url = Url::parse(input)
        .map_err(|e| Error::UnsafeUrl(format!("unparseable provider URL: {e}")))?;

    if url.scheme() != "https" {
        return Err(Error::UnsafeUrl("provider URL must use HTTPS".into()));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::UnsafeUrl(
            "provider URL must not contain credentials".into(),
        ));
    }
    if url.port().is_some_and(|port| port != 443) {
        return Err(Error::UnsafeUrl(
            "provider URL must use the default HTTPS port".into(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(Error::UnsafeUrl(
            "provider URL must not contain query parameters or fragments".into(),
        ));
    }

    let host = url
        .host_str()
        .ok_or_else(|| Error::UnsafeUrl("provider URL has no host".into()))?
        .to_ascii_lowercase();
    let stripped = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    let canonical = stripped.trim_end_matches('.');

    let is_localhost_name = canonical == "localhost" || canonical.ends_with(".localhost");
    let is_private_name = canonical.ends_with(".local")
        || canonical.ends_with(".internal")
        || canonical == "metadata.goog"
        || canonical.ends_with(".metadata.goog");

    let literal = stripped.parse::<IpAddr>().map_err(|_| ()).ok().or_else(|| {
        // url::Url keeps IPv6 hosts bracketed in host_str(); parse handles
        // the stripped form above, this is a defensive second attempt.
        format!("[{stripped}]").parse::<IpAddr>().ok()
    });

    let resolved_ips = if let Some(ip) = literal {
        if !is_allowed_ip(ip, policy) {
            return Err(Error::UnsafeUrl(format!(
                "provider host {stripped} is not public"
            )));
        }
        vec![ip]
    } else if (is_private_name && !policy.allow_private_networks)
        || (is_localhost_name && !policy.allow_loopback && !policy.allow_private_networks)
    {
        return Err(Error::UnsafeUrl(format!(
            "provider host {stripped} is local"
        )));
    } else {
        // DNS-rebinding defence: validate every resolved address, not just the
        // first, and return them for connection pinning.
        let resolved = resolver.resolve(canonical).await?;
        if resolved.is_empty() {
            return Err(Error::UnsafeUrl(format!(
                "provider host {stripped} did not resolve"
            )));
        }
        if resolved
            .iter()
            .copied()
            .any(|ip| !is_allowed_ip(ip, policy))
        {
            return Err(Error::UnsafeUrl(format!(
                "provider host {stripped} resolves to a private address"
            )));
        }
        resolved
    };

    let trimmed_path = url.path().trim_end_matches('/').to_string();
    if trimmed_path.is_empty() {
        url.set_path("/");
    } else {
        url.set_path(&trimmed_path);
    }

    Ok((url, resolved_ips))
}

/// Validate and normalise a provider base URL (no trailing slash).
pub async fn validate_provider_url(
    input: &str,
    policy: &UrlPolicy,
    resolver: &dyn DnsResolver,
) -> Result<Url> {
    let (url, _) = validate_and_resolve_provider_url(input, policy, resolver).await?;
    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    fn resolver() -> StaticDnsResolver {
        StaticDnsResolver::new()
            .with(
                "api.public.example",
                vec![IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34))],
            )
            .with(
                "evil.example",
                vec![IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))],
            )
    }

    #[tokio::test]
    async fn accepts_public_https_url() {
        let url = validate_provider_url(
            "https://api.public.example/v1/",
            &UrlPolicy::default(),
            &resolver(),
        )
        .await
        .unwrap();
        assert_eq!(url.as_str(), "https://api.public.example/v1");
    }

    #[tokio::test]
    async fn rejects_unsafe_schemes_credentials_and_ports() {
        for input in [
            "http://api.public.example/v1",
            "https://user:pass@api.public.example/v1",
            "https://api.public.example:8443/v1",
        ] {
            assert!(
                validate_provider_url(input, &UrlPolicy::default(), &resolver())
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn rejects_private_literals_and_dns_rebinding() {
        for input in [
            "https://127.0.0.1/v1",
            "https://10.0.0.5/v1",
            "https://169.254.169.254/latest/meta-data",
            "https://localhost/v1",
            "https://service.local/v1",
            "https://evil.example/v1",
            "https://[fd00::1]/v1",
            "https://[2001:db8::1]/v1",
        ] {
            assert!(
                validate_provider_url(input, &UrlPolicy::default(), &resolver())
                    .await
                    .is_err(),
                "expected rejection: {input}"
            );
        }
    }

    #[tokio::test]
    async fn loopback_can_be_allowed_for_local_testing() {
        let policy = UrlPolicy {
            allow_loopback: true,
            allow_private_networks: false,
        };
        assert!(
            validate_provider_url("https://127.0.0.1:8443/v1", &policy, &resolver())
                .await
                .is_err()
        ); // port still rejected
        assert!(
            validate_provider_url("https://127.0.0.1/v1", &policy, &resolver())
                .await
                .is_ok()
        );
        // Loopback flag must NOT open cloud metadata or private RFC1918 ranges.
        assert!(
            validate_provider_url("https://169.254.169.254/v1", &policy, &resolver())
                .await
                .is_err()
        );
        assert!(
            validate_provider_url("https://10.0.0.5/v1", &policy, &resolver())
                .await
                .is_err()
        );
        assert!(is_special_address(IpAddr::V6(Ipv6Addr::LOCALHOST)));
    }

    #[tokio::test]
    async fn rejects_special_ipv6_trailing_dots_queries_and_fragments() {
        let r = resolver();
        for input in [
            "https://[64:ff9b::169.254.169.254]/v1",
            "https://[2002:7f00:0001::]/v1",
            "https://[2001::1]/v1",
            "https://[100::1]/v1",
            "https://[fec0::1]/v1",
            "https://localhost./v1",
            "https://service.local./v1",
            "https://metadata.goog/v1",
            "https://api.public.example/v1?api_key=leak",
            "https://api.public.example/v1#frag",
        ] {
            assert!(
                validate_provider_url(input, &UrlPolicy::default(), &r)
                    .await
                    .is_err(),
                "expected rejection: {input}"
            );
        }
        assert!(
            validate_provider_url("https://API.PUBLIC.EXAMPLE/v1", &UrlPolicy::default(), &r)
                .await
                .is_ok()
        );
    }
}
