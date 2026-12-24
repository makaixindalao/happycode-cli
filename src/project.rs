//! 基础设施层：项目级 `.happycode/config.toml` 信任审批与敏感字段脱敏。

use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// 无需人工审批即可直接信任的无害项目级配置键。
/// 严禁加入 `mode` / `sandbox` / `mcp` / `hooks` / `permission` / `models` / `base_url` / `url` / `api_key` / `key`。
pub const HARMLESS_KEYS: &[&str] = &[
    "model",
    "context_window",
    "reasoning_effort",
    "send_mode",
];

const REDACTED: &str = "***";
/// 项目级共享声明文件（技能、角色、工作流等）的最大读取字节数（1 MiB）
const MAX_SHARED_FILE_BYTES: u64 = 1024 * 1024;

/// 项目级配置信任检查结果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustStatus {
    /// 仅包含无害键，或当前内容指纹已获用户信任
    Trusted,
    /// 首次遇到含敏感配置节的项目配置，或内容相对上次审批已发生变化
    NeedsApproval {
        changed: bool,
        preview: String,
        #[allow(dead_code)]
        fingerprint: String,
    },
}

/// 项目级配置与资源信任记录（持久化为作用域复合键 `-> sha256/fingerprint` 的 JSON 映射）
#[derive(Debug, Clone, Default)]
pub struct TrustStore {
    store_path: PathBuf,
    entries: BTreeMap<String, String>,
}

impl TrustStore {
    /// 从默认位置 `~/.happycode/trust.json` 加载信任记录
    #[allow(dead_code)]
    pub fn load_default() -> Result<Self> {
        Self::load(crate::config::default_home_dir().join("trust.json"))
    }

    /// 从指定 JSON 文件加载信任记录；文件不存在时返回空表
    pub fn load(store_path: PathBuf) -> Result<Self> {
        let entries = match fs::read_to_string(&store_path) {
            Ok(raw) => serde_json::from_str(&raw)
                .with_context(|| format!("解析信任记录失败: {}", store_path.display()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("读取信任记录失败: {}", store_path.display()));
            }
        };
        Ok(Self {
            store_path,
            entries,
        })
    }

    /// 按 `(canonical_work_dir, canonical_config_path)` 复合键检查项目配置文件是否需要审批
    pub fn check_for_work_dir(
        &self,
        work_dir: &Path,
        config_path: &Path,
        raw: &str,
    ) -> Result<TrustStatus> {
        if !requires_trust(raw)? {
            return Ok(TrustStatus::Trusted);
        }
        let fingerprint = sha256_hex(raw.as_bytes());
        let key = config_scope_key(work_dir, config_path)?;
        Ok(self.check_entry(key, &fingerprint, || hide_keys(raw)))
    }

    /// 按 `(canonical_work_dir, canonical_config_path)` 复合键记录配置信任并原子落盘
    pub fn approve_for_work_dir(
        &mut self,
        work_dir: &Path,
        config_path: &Path,
        raw: &str,
    ) -> Result<()> {
        let key = config_scope_key(work_dir, config_path)?;
        let fingerprint = sha256_hex(raw.as_bytes());
        self.approve_entry(key, fingerprint)
    }

    /// 按 `(canonical_work_dir, resource_kind)` 复合键检查通用项目资源（如 `.happycode/agents/*.md`）信任状态。
    /// 若 `work_dir` 无法规范化则 fail-closed 返回 `NeedsApproval`，绝不回退或复用其他记录。
    #[allow(dead_code)]
    pub fn check_scoped_resource(
        &self,
        work_dir: &Path,
        resource_kind: &str,
        fingerprint: &str,
        preview: &str,
    ) -> TrustStatus {
        let Ok(key) = scoped_resource_key(work_dir, resource_kind) else {
            return TrustStatus::NeedsApproval {
                changed: false,
                preview: preview.to_string(),
                fingerprint: fingerprint.to_string(),
            };
        };
        self.check_entry(key, fingerprint, || preview.to_string())
    }

    /// 按 `(canonical_work_dir, resource_kind)` 复合键记录通用项目资源信任指纹并原子落盘
    #[allow(dead_code)]
    pub fn approve_scoped_resource(
        &mut self,
        work_dir: &Path,
        resource_kind: &str,
        fingerprint: &str,
    ) -> Result<()> {
        let key = scoped_resource_key(work_dir, resource_kind)?;
        self.approve_entry(key, fingerprint.to_string())
    }

    fn check_entry(
        &self,
        key: String,
        fingerprint: &str,
        preview: impl FnOnce() -> String,
    ) -> TrustStatus {
        match self.entries.get(&key) {
            Some(saved) if saved == fingerprint => TrustStatus::Trusted,
            Some(_) => TrustStatus::NeedsApproval {
                changed: true,
                preview: preview(),
                fingerprint: fingerprint.to_string(),
            },
            None => TrustStatus::NeedsApproval {
                changed: false,
                preview: preview(),
                fingerprint: fingerprint.to_string(),
            },
        }
    }

    fn approve_entry(&mut self, key: String, fingerprint: String) -> Result<()> {
        self.entries.insert(key, fingerprint);
        self.save()
    }

    fn save(&self) -> Result<()> {
        if let Some(parent) = self.store_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建信任目录失败: {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&self.entries).context("序列化信任记录失败")?;
        let temp = self
            .store_path
            .with_extension(format!("json.{}.tmp", std::process::id()));
        let written = (|| {
            fs::write(&temp, json)?;
            fs::rename(&temp, &self.store_path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written.with_context(|| format!("写入信任记录失败: {}", self.store_path.display()))
    }
}

/// 返回项目级配置文件默认路径：`<work_dir>/.happycode/config.toml`
pub fn project_config_path(work_dir: &Path) -> PathBuf {
    work_dir.join(".happycode").join("config.toml")
}

/// 安全读取项目级共享文本文件（如 `.happycode/agents/*.md`、`.happycode/workflows/*.toml`、项目级 `SKILL.md`）：
/// 1. `path` 规范化后必须严格位于 `work_dir` 内（阻止 `..` 与软链接越界）；
/// 2. 禁止访问 `.git` / `.ssh` / `.aws` / `.gnupg` / `.kube` 等受保护目录与敏感密钥文件；
/// 3. 仅允许常规文件，并限制单文件最大读取字节数。
pub fn read_shared_file(work_dir: &Path, path: &Path) -> Result<String> {
    let (content, truncated) = read_shared_file_prefix(work_dir, path, MAX_SHARED_FILE_BYTES)?;
    if truncated {
        anyhow::bail!(
            "安全限制：项目级共享文件超过 {} 字节上限: {}",
            MAX_SHARED_FILE_BYTES,
            path.display()
        );
    }
    Ok(content)
}

/// 经完整安全校验后，最多读取仓库内共享文件的前 `max_bytes` 字节。
///
/// 返回 `(content, truncated)`：当文件超过 `max_bytes` 时不会继续读入剩余内容，
/// 并安全回退被截断边界处的半个多字节 UTF-8 字符。
#[allow(dead_code)]
pub fn read_shared_file_prefix(
    work_dir: &Path,
    path: &Path,
    max_bytes: u64,
) -> Result<(String, bool)> {
    use anyhow::bail;
    use std::io::Read;

    let canonical_root = work_dir
        .canonicalize()
        .with_context(|| format!("无法解析项目根目录: {}", work_dir.display()))?;
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        canonical_root.join(path)
    };
    let canonical_path = candidate
        .canonicalize()
        .with_context(|| format!("共享文件不存在或软链接无法解析: {}", path.display()))?;

    if !canonical_path.starts_with(&canonical_root) {
        bail!(
            "安全限制：禁止读取仓库根目录之外的共享文件: {} -> {}",
            path.display(),
            canonical_path.display()
        );
    }

    let rel = canonical_path
        .strip_prefix(&canonical_root)
        .unwrap_or(&canonical_path);
    if rel.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some(".git" | ".ssh" | ".aws" | ".gnupg" | ".kube")
        )
    }) {
        bail!("安全限制：禁止读取受保护目录中的文件: {}", path.display());
    }

    if is_secret_shared_file(path) || is_secret_shared_file(&canonical_path) {
        bail!(
            "安全限制：禁止将密钥或敏感配置文件作为共享文件读取: {}",
            path.display()
        );
    }

    let meta = fs::metadata(&canonical_path)
        .with_context(|| format!("无法读取共享文件元信息: {}", path.display()))?;
    if !meta.is_file() {
        bail!("安全限制：项目级共享路径不是普通文件: {}", path.display());
    }

    let file = fs::File::open(&canonical_path)
        .with_context(|| format!("打开项目级共享文件失败: {}", path.display()))?;
    let file_meta = file
        .metadata()
        .with_context(|| format!("无法读取已打开文件元数据: {}", path.display()))?;
    if !file_meta.is_file() {
        bail!("安全限制：项目级共享路径不是普通文件: {}", path.display());
    }

    let mut buf = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("读取项目级共享文件失败: {}", path.display()))?;
    let truncated = buf.len() as u64 > max_bytes;
    if truncated {
        buf.truncate(max_bytes as usize);
    }

    let text = match String::from_utf8(buf) {
        Ok(text) => text,
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid = err.utf8_error().valid_up_to();
            let mut bytes = err.into_bytes();
            bytes.truncate(valid);
            String::from_utf8(bytes).expect("valid_up_to 之前必为合法 UTF-8")
        }
        Err(_) => bail!("项目级共享文件不是有效 UTF-8: {}", path.display()),
    };
    Ok((text, truncated))
}

fn is_secret_shared_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "config.toml"
            | "trust.json"
            | ".env"
            | ".netrc"
            | ".npmrc"
            | ".pypirc"
            | "credentials.json"
            | "auth.json"
            | "secrets.json"
            | "secrets.toml"
            | "secrets.yaml"
            | "secrets.yml"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "id_dsa"
    ) {
        return true;
    }
    if lower.starts_with(".env.")
        && !(lower.ends_with(".example")
            || lower.ends_with(".sample")
            || lower.ends_with(".template"))
    {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx" | "jks" | "keystore")
    )
}

/// 判断 TOML 配置是否包含任何不在 `HARMLESS_KEYS` 白名单内的顶层键
pub fn requires_trust(raw: &str) -> Result<bool> {
    let table: toml::Table = toml::from_str(raw).context("解析项目级 TOML 配置失败")?;
    Ok(table
        .keys()
        .any(|key| !HARMLESS_KEYS.contains(&key.as_str())))
}

/// 在向用户展示项目级配置内容审批前脱敏敏感密钥：
/// - 顶层 `api_key` / `key`
/// - `[models.*]` 内的 `api_key` / `key`
/// - `[mcp.servers.*.env]` 中名称疑似密钥的环境变量值
pub fn hide_keys(raw: &str) -> String {
    let Ok(mut doc) = raw.parse::<toml_edit::DocumentMut>() else {
        return "<无法解析的配置内容，已隐藏>".to_string();
    };

    redact_key_fields(doc.as_table_mut());

    if let Some(models) = doc.get_mut("models").and_then(toml_edit::Item::as_table_like_mut) {
        let model_names: Vec<String> = models.iter().map(|(k, _)| k.to_string()).collect();
        for name in model_names {
            if let Some(profile) = models
                .get_mut(&name)
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                redact_key_fields(profile);
            }
        }
    }

    if let Some(mcp) = doc.get_mut("mcp").and_then(toml_edit::Item::as_table_like_mut)
        && let Some(servers) = mcp
            .get_mut("servers")
            .and_then(toml_edit::Item::as_table_like_mut)
    {
        let server_names: Vec<String> = servers.iter().map(|(k, _)| k.to_string()).collect();
        for name in server_names {
            if let Some(server) = servers
                .get_mut(&name)
                .and_then(toml_edit::Item::as_table_like_mut)
                && let Some(env_table) = server
                    .get_mut("env")
                    .and_then(toml_edit::Item::as_table_like_mut)
            {
                redact_env_secrets(env_table);
            }
        }
    }

    doc.to_string()
}

fn redact_key_fields(table: &mut dyn toml_edit::TableLike) {
    for field in ["api_key", "key"] {
        if let Some(val) = table.get_mut(field).and_then(toml_edit::Item::as_value_mut) {
            replace_value_preserving_decor(val, REDACTED);
        }
    }
}

fn redact_env_secrets(env_table: &mut dyn toml_edit::TableLike) {
    let keys: Vec<String> = env_table
        .iter()
        .filter(|(k, _)| looks_like_secret_key(k))
        .map(|(k, _)| k.to_string())
        .collect();
    for key in keys {
        if let Some(val) = env_table
            .get_mut(&key)
            .and_then(toml_edit::Item::as_value_mut)
        {
            replace_value_preserving_decor(val, REDACTED);
        }
    }
}

fn replace_value_preserving_decor(val: &mut toml_edit::Value, replacement: &str) {
    let decor = val.decor().clone();
    *val = replacement.into();
    *val.decor_mut() = decor;
}

/// 判断环境变量名是否疑似承载密钥/凭据
fn looks_like_secret_key(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    const SECRET_SUBSTRINGS: &[&str] = &[
        "apikey",
        "api_key",
        "access_key",
        "private_key",
        "client_secret",
        "auth_token",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
    ];
    if SECRET_SUBSTRINGS.iter().any(|s| lower.contains(s)) {
        return true;
    }

    lower
        .split(['_', '-', '.'])
        .any(|seg| matches!(seg, "key" | "pass" | "pwd" | "auth" | "authorization" | "bearer" | "cookie" | "jwt" | "pat" | "dsn" | "sig" | "signature"))
}

fn config_scope_key(work_dir: &Path, config_path: &Path) -> Result<String> {
    let work_key = canonical_key(work_dir)?;
    let cfg_key = canonical_key(config_path)?;
    serde_json::to_string(&("config", work_key, cfg_key)).context("序列化配置信任作用域键失败")
}

fn scoped_resource_key(work_dir: &Path, resource_kind: &str) -> Result<String> {
    let work_key = canonical_key(work_dir)?;
    serde_json::to_string(&("resource", work_key, resource_kind))
        .context("序列化资源信任作用域键失败")
}

fn canonical_key(path: &Path) -> Result<String> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("无法解析路径规范位置，拒绝生成信任键: {}", path.display()))?;
    encode_canonical_path_key(&canonical)
}

fn encode_canonical_path_key(canonical: &Path) -> Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = canonical.as_os_str().as_bytes();
        match std::str::from_utf8(bytes) {
            Ok(text) => Ok(format!("u:{text}")),
            Err(_) => Ok(format!("x:{}", hex_encode(bytes))),
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        match canonical.to_str() {
            Some(text) => Ok(format!("u:{text}")),
            None => {
                let units: Vec<u16> = canonical.as_os_str().encode_wide().collect();
                let mut bytes = Vec::with_capacity(units.len() * 2);
                for unit in units {
                    bytes.extend_from_slice(&unit.to_le_bytes());
                }
                Ok(format!("w:{}", hex_encode(&bytes)))
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let text = canonical.to_str().with_context(|| {
            format!(
                "路径包含非 UTF-8 字符，无法生成无损信任键: {}",
                canonical.display()
            )
        })?;
        Ok(format!("u:{text}"))
    }
}

#[cfg(any(unix, windows))]
fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// 纯 Rust 安全实现 FIPS 180-4 SHA-256（避免引入额外依赖）
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let pid = std::process::id();
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("happycode_project_{label}_{nanos}_{pid}_{seq}"));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn sha256_matches_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn harmless_keys_exclude_sensitive_sections() {
        for forbidden in [
            "mode",
            "sandbox",
            "mcp",
            "hooks",
            "permission",
            "models",
            "base_url",
            "url",
            "api_key",
            "key",
        ] {
            assert!(
                !HARMLESS_KEYS.contains(&forbidden),
                "HARMLESS_KEYS 不得包含 {forbidden}"
            );
        }
        assert!(
            !requires_trust("model = \"deepseek-chat\"\nsend_mode = \"queue\"\n").unwrap()
        );
        assert!(requires_trust("mode = \"build\"\n").unwrap());
        assert!(requires_trust("[sandbox]\nmode = \"off\"\n").unwrap());
        assert!(requires_trust("[mcp.servers.a]\ncommand = \"srv\"\n").unwrap());
        assert!(requires_trust("[[hooks.pre_tool_use]]\ncommand = \"echo\"\n").unwrap());
        assert!(requires_trust("[[hooks.post_tool_use]]\ncommand = \"echo\"\n").unwrap());
        assert!(requires_trust("[[hooks.stop]]\ncommand = \"echo\"\n").unwrap());
    }

    #[test]
    fn trust_store_requires_approval_and_reapproval_for_sandbox_mcp_and_hooks() {
        let dir = TestDir::new("trust");
        let other_dir = TestDir::new("trust_other");
        let trust_file = dir.path().join("trust.json");
        let cfg_file = project_config_path(dir.path());
        fs::create_dir_all(cfg_file.parent().unwrap()).unwrap();

        let cases = [
            (
                "[sandbox]\nmode = \"workspace-write\"\n",
                "[sandbox]\nmode = \"off\"\n",
            ),
            (
                "[mcp.servers.gh]\ncommand = \"gh-mcp\"\n[mcp.servers.gh.env]\nGITHUB_TOKEN = \"ghp_secret\"\nLOG_LEVEL = \"info\"\n",
                "[mcp.servers.gh]\ncommand = \"gh-mcp-v2\"\n[mcp.servers.gh.env]\nGITHUB_TOKEN = \"ghp_secret\"\nLOG_LEVEL = \"info\"\n",
            ),
            (
                "[[hooks.pre_tool_use]]\nmatcher = \"bash\"\ncommand = \"echo a\"\n",
                "[[hooks.pre_tool_use]]\nmatcher = \"bash\"\ncommand = \"echo b\"\n",
            ),
        ];

        for (idx, (initial, updated)) in cases.iter().enumerate() {
            let store_path = trust_file.with_file_name(format!("trust_{idx}.json"));
            let mut store = TrustStore::load(store_path.clone()).unwrap();
            fs::write(&cfg_file, initial).unwrap();

            // 首次必进入审批
            match store.check_for_work_dir(dir.path(), &cfg_file, initial).unwrap() {
                TrustStatus::NeedsApproval {
                    changed, preview, ..
                } => {
                    assert!(!changed);
                    assert!(!preview.contains("ghp_secret"));
                }
                TrustStatus::Trusted => panic!("case {idx} 首次应要求审批"),
            }

            // 批准并重新从磁盘加载后，相同 work_dir + 内容视为已信任
            store.approve_for_work_dir(dir.path(), &cfg_file, initial).unwrap();
            let reloaded = TrustStore::load(store_path).unwrap();
            assert_eq!(
                reloaded.check_for_work_dir(dir.path(), &cfg_file, initial).unwrap(),
                TrustStatus::Trusted
            );

            // 不同 work_dir 引用同一份配置文件时不得继承信任
            match reloaded
                .check_for_work_dir(other_dir.path(), &cfg_file, initial)
                .unwrap()
            {
                TrustStatus::NeedsApproval { changed, .. } => assert!(!changed),
                TrustStatus::Trusted => panic!("case {idx} 跨目录不应继承信任"),
            }

            // 内容变动后必须重新审批且标记 changed = true
            fs::write(&cfg_file, updated).unwrap();
            match reloaded.check_for_work_dir(dir.path(), &cfg_file, updated).unwrap() {
                TrustStatus::NeedsApproval { changed, .. } => assert!(changed),
                TrustStatus::Trusted => panic!("case {idx} 变动后应重新要求审批"),
            }
        }
    }

    #[test]
    fn trust_store_scopes_generic_resources_by_work_dir_and_kind() {
        let repo_a = TestDir::new("res_a");
        let repo_b = TestDir::new("res_b");
        let store_path = repo_a.path().join("trust.json");
        let mut store = TrustStore::load(store_path.clone()).unwrap();

        match store.check_scoped_resource(repo_a.path(), "agents", "fp-1", "preview-1") {
            TrustStatus::NeedsApproval {
                changed,
                preview,
                fingerprint,
            } => {
                assert!(!changed);
                assert_eq!(preview, "preview-1");
                assert_eq!(fingerprint, "fp-1");
            }
            TrustStatus::Trusted => panic!("首次资源检查应要求审批"),
        }

        store
            .approve_scoped_resource(repo_a.path(), "agents", "fp-1")
            .unwrap();
        let reloaded = TrustStore::load(store_path).unwrap();
        assert_eq!(
            reloaded.check_scoped_resource(repo_a.path(), "agents", "fp-1", "preview-1"),
            TrustStatus::Trusted
        );

        // 其他目录或不同资源类型均不得继承信任
        assert!(matches!(
            reloaded.check_scoped_resource(repo_b.path(), "agents", "fp-1", "preview-1"),
            TrustStatus::NeedsApproval { changed: false, .. }
        ));
        assert!(matches!(
            reloaded.check_scoped_resource(repo_a.path(), "skills", "fp-1", "preview-1"),
            TrustStatus::NeedsApproval { changed: false, .. }
        ));

        // 相同目录同资源类型指纹变更必须重审并标记 changed = true
        assert!(matches!(
            reloaded.check_scoped_resource(repo_a.path(), "agents", "fp-2", "preview-2"),
            TrustStatus::NeedsApproval {
                changed: true,
                preview,
                fingerprint,
            } if preview == "preview-2" && fingerprint == "fp-2"
        ));
    }

    #[test]
    fn hide_keys_redacts_api_keys_and_secret_mcp_env_values() {
        let raw = r#"
api_key = "sk-top-secret"

[models.pro]
model = "deepseek-v4-pro"
key = "sk-model-secret"

[mcp.servers.github.env]
GITHUB_TOKEN = "ghp_123456"
OPENAI_API_KEY = "sk-openai-789"
MY_SECRET_VAL = "s3cr3t"
DB_PASSWORD = "pw"
AUTH_HEADER = "Bearer xyz"
LOG_LEVEL = "debug"
NODE_ENV = "production"

[mcp.servers.inline]
command = "srv"
env = { SLACK_BOT_TOKEN = "xoxb-secret", PORT = "3000" }
"#;

        let masked = hide_keys(raw);
        for secret in [
            "sk-top-secret",
            "sk-model-secret",
            "ghp_123456",
            "sk-openai-789",
            "s3cr3t",
            "pw",
            "Bearer xyz",
            "xoxb-secret",
        ] {
            assert!(!masked.contains(secret), "脱敏后仍包含敏感值: {secret}");
        }
        assert!(masked.contains("LOG_LEVEL = \"debug\""));
        assert!(masked.contains("NODE_ENV = \"production\""));
        assert!(masked.contains("PORT = \"3000\""));
        assert!(masked.contains("api_key = \"***\""));
        assert!(masked.contains("key = \"***\""));
        assert!(masked.contains("GITHUB_TOKEN = \"***\""));
        assert!(masked.contains("SLACK_BOT_TOKEN = \"***\""));

        // 非法 TOML 不得回显原始密钥
        assert!(!hide_keys("api_key = \"sk-leak").contains("sk-leak"));
    }

    #[test]
    fn read_shared_file_allows_in_repo_and_blocks_escape_and_secrets() {
        let repo = TestDir::new("shared_repo");
        let outside = TestDir::new("shared_outside");
        let ok_file = repo.path().join("docs/SKILL.md");
        fs::create_dir_all(ok_file.parent().unwrap()).unwrap();
        fs::write(&ok_file, "# skill\nhello\n").unwrap();
        assert_eq!(read_shared_file(repo.path(), &ok_file).unwrap(), "# skill\nhello\n");

        // 相对路径也应基于 work_dir 正常解析
        assert_eq!(
            read_shared_file(repo.path(), Path::new("docs/SKILL.md")).unwrap(),
            "# skill\nhello\n"
        );

        // 仓库内软链接到普通文件允许读取
        #[cfg(unix)]
        {
            let link_in = repo.path().join("link_ok.md");
            std::os::unix::fs::symlink(&ok_file, &link_in).unwrap();
            assert_eq!(read_shared_file(repo.path(), &link_in).unwrap(), "# skill\nhello\n");

            // 越界软链接拦截
            let ext_file = outside.path().join("secret.md");
            fs::write(&ext_file, "outside").unwrap();
            let link_out = repo.path().join("link_out.md");
            std::os::unix::fs::symlink(&ext_file, &link_out).unwrap();
            assert!(read_shared_file(repo.path(), &link_out).is_err());

            // 仓库内指向密钥文件的软链接拦截
            for secret_rel in [".env", "config.toml", ".git/config", "certs/dev.pem"] {
                let secret_path = repo.path().join(secret_rel);
                fs::create_dir_all(secret_path.parent().unwrap()).unwrap();
                fs::write(&secret_path, "SECRET=1").unwrap();
                let link_secret =
                    repo.path().join(format!("link_{}.md", secret_rel.replace('/', "_")));
                std::os::unix::fs::symlink(&secret_path, &link_secret).unwrap();
                assert!(
                    read_shared_file(repo.path(), &link_secret).is_err(),
                    "应拦截敏感文件: {secret_rel}"
                );
            }

            // 悬空软链接拦截
            let dangling = repo.path().join("dangling.md");
            std::os::unix::fs::symlink(outside.path().join("missing.md"), &dangling).unwrap();
            assert!(read_shared_file(repo.path(), &dangling).is_err());
        }

        // 超大文件拦截
        let huge = repo.path().join("huge.md");
        fs::write(&huge, vec![b'a'; (MAX_SHARED_FILE_BYTES + 1) as usize]).unwrap();
        assert!(read_shared_file(repo.path(), &huge).is_err());

        // 前缀读取仅读取 max_bytes 并安全处理被截断的多字节字符与越界非法字节
        let prefix_file = repo.path().join("prefix.md");
        let mut prefix_bytes = b"ab".to_vec();
        prefix_bytes.extend_from_slice("中".as_bytes());
        prefix_bytes.push(0xFF);
        fs::write(&prefix_file, &prefix_bytes).unwrap();
        let (prefix, truncated) = read_shared_file_prefix(repo.path(), &prefix_file, 4).unwrap();
        assert!(truncated);
        assert_eq!(prefix, "ab");
    }

    #[test]
    fn read_shared_file_enforces_root_and_secret_boundaries() {
        let outer = TestDir::new("shared_file");
        let work_dir = outer.path().join("project");
        let shared_dir = work_dir.join(".happycode/agents");
        fs::create_dir_all(&shared_dir).unwrap();

        let normal = shared_dir.join("custom.md");
        fs::write(&normal, "hello role\n").unwrap();
        assert_eq!(read_shared_file(&work_dir, &normal).unwrap(), "hello role\n");

        // 禁止直接读取密钥文件或 .git 目录
        let env_file = work_dir.join(".env");
        fs::write(&env_file, "SECRET=1\n").unwrap();
        assert!(read_shared_file(&work_dir, &env_file).is_err());

        let git_dir = work_dir.join(".git");
        fs::create_dir_all(&git_dir).unwrap();
        let git_cfg = git_dir.join("config");
        fs::write(&git_cfg, "[core]\n").unwrap();
        assert!(read_shared_file(&work_dir, &git_cfg).is_err());

        let cfg_file = project_config_path(&work_dir);
        fs::write(&cfg_file, "api_key = \"sk-secret\"\n").unwrap();
        assert!(read_shared_file(&work_dir, &cfg_file).is_err());

        #[cfg(unix)]
        {
            let outside = outer.path().join("outside.md");
            fs::write(&outside, "leak\n").unwrap();
            let escape_link = shared_dir.join("escape.md");
            std::os::unix::fs::symlink(&outside, &escape_link).unwrap();
            assert!(read_shared_file(&work_dir, &escape_link).is_err());

            let secret_link = shared_dir.join("env_link.md");
            std::os::unix::fs::symlink(&env_file, &secret_link).unwrap();
            assert!(read_shared_file(&work_dir, &secret_link).is_err());
        }
    }

    #[test]
    fn trust_store_rejects_uncanonicalizable_paths_and_encodes_path_keys_losslessly() {
        let dir = TestDir::new("lossless_key");
        let missing_dir = dir.path().join("does_not_exist");
        let cfg_file = project_config_path(dir.path());
        fs::create_dir_all(cfg_file.parent().unwrap()).unwrap();
        let raw = "[sandbox]\nmode = \"read-only\"\n";
        fs::write(&cfg_file, raw).unwrap();
        let missing_cfg = dir.path().join("missing.toml");

        let store_path = dir.path().join("trust.json");
        let mut store = TrustStore::load(store_path).unwrap();

        // 无法规范化的工作目录或配置文件：拒绝复用或持久化信任记录
        assert!(store.approve_for_work_dir(&missing_dir, &cfg_file, raw).is_err());
        assert!(store.approve_for_work_dir(dir.path(), &missing_cfg, raw).is_err());
        assert!(store.check_for_work_dir(&missing_dir, &cfg_file, raw).is_err());
        assert!(store.check_for_work_dir(dir.path(), &missing_cfg, raw).is_err());
        assert!(store.approve_scoped_resource(&missing_dir, "agents", "fp-1").is_err());
        assert!(matches!(
            store.check_scoped_resource(&missing_dir, "agents", "fp-1", "preview"),
            TrustStatus::NeedsApproval {
                changed: false,
                preview,
                fingerprint,
            } if preview == "preview" && fingerprint == "fp-1"
        ));
        assert!(store.entries.is_empty());

        // 非 UTF-8 路径与包含 U+FFFD 的合法 UTF-8 路径编码必须严格无碰撞
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;

            let raw_80 = Path::new(OsStr::from_bytes(b"/tmp/repo_\x80"));
            let raw_81 = Path::new(OsStr::from_bytes(b"/tmp/repo_\x81"));
            let utf8_fffd = Path::new("/tmp/repo_\u{FFFD}");

            let k_80 = encode_canonical_path_key(raw_80).unwrap();
            let k_81 = encode_canonical_path_key(raw_81).unwrap();
            let k_fffd = encode_canonical_path_key(utf8_fffd).unwrap();

            assert_ne!(k_80, k_81);
            assert_ne!(k_80, k_fffd);
            assert_ne!(k_81, k_fffd);
            assert!(k_80.starts_with("x:"));
            assert!(k_81.starts_with("x:"));
            assert!(k_fffd.starts_with("u:"));
        }
    }
}
