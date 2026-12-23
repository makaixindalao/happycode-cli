//! 基础设施层：替换文件内容。先把新内容完整写到同目录的临时文件，再一步换上去，
//! 磁盘写满或进程中途退出时，原文件保持不变。不能换新文件的（如有硬链接）直接写入，
//! 写入失败时恢复原内容。

use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// 写入文件，不存在时新建。已有文件的权限与扩展属性不变，软链接写到它指向的文件
pub fn replace(path: &Path, content: &[u8]) -> io::Result<()> {
    let target = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    // 换上新文件不需要原文件可写，因此先以写入方式打开，确认用户允许修改它
    let existing = match OpenOptions::new().write(true).open(&target) {
        Ok(file) => Some(file),
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => return Err(err),
    };
    // 目录不允许新建文件、跨挂载点等情况下换不上去，只能直接写
    let swapped = swap(&target, existing.as_ref(), content)?;
    match existing {
        _ if swapped => Ok(()),
        Some(file) => overwrite(&target, file, content),
        None => fs::write(&target, content),
    }
}

/// 写好临时文件后换上去；不适合这样做时返回 `false`，原文件没有变化
fn swap(target: &Path, existing: Option<&File>, content: &[u8]) -> io::Result<bool> {
    let Ok((temp, mut file)) = create_beside(target) else {
        return Ok(false);
    };
    let swapped = (|| {
        if let Some(existing) = existing {
            let metadata = existing.metadata()?;
            if !is_replaceable(&metadata, &file.metadata()?) {
                return Ok(false);
            }
            // 先设好权限再写内容，避免短暂可被他人读取
            file.set_permissions(metadata.permissions())?;
            if !copy_attributes(target, &file) {
                return Ok(false);
            }
        }
        file.write_all(content)?;
        file.sync_all()?;
        Ok(fs::rename(&temp, target).is_ok())
    })();
    if !matches!(swapped, Ok(true)) {
        let _ = fs::remove_file(&temp);
    }
    swapped
}

/// 直接写入原文件。不先清空：空间不足时，原来占用的部分还能用来写回原内容
fn overwrite(target: &Path, mut file: File, content: &[u8]) -> io::Result<()> {
    if !file.metadata()?.is_file() {
        return file.write_all(content);
    }
    let old = fs::read(target)?;
    let mut write = |content: &[u8]| {
        file.rewind()?;
        file.write_all(content)?;
        file.set_len(content.len() as u64)?;
        file.sync_all()
    };
    let Err(err) = write(content) else {
        return Ok(());
    };
    let _ = write(&old);
    let _ = file.set_len(old.len() as u64);
    if fs::read(target).is_ok_and(|now| now == old) {
        return Err(err);
    }
    Err(io::Error::new(
        err.kind(),
        format!("{err}；原内容没能完整恢复，请检查这个文件"),
    ))
}

/// 带上扩展属性（Linux 的 ACL 也在其中），个别不允许复制的跳过。
/// 有的属性太大而带不过去时返回 `false`，应改为直接写原文件
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn copy_attributes(from: &Path, to: &File) -> bool {
    use rustix::fs::{XattrFlags, fsetxattr, getxattr, listxattr};
    use rustix::io::Errno;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    // Linux 上名称列表与单个值都不超过 64 KiB
    let (mut names, mut value) = (vec![0; 64 * 1024], vec![0; 64 * 1024 + 1]);
    let len = match listxattr(from, names.as_mut_slice()) {
        Ok(len) => len,
        Err(err) => return err != Errno::RANGE,
    };
    let names = names[..len].split(|byte| *byte == 0);
    for name in names.filter(|name| !name.is_empty()).map(OsStr::from_bytes) {
        match getxattr(from, name, value.as_mut_slice()) {
            // macOS 的资源分支放不下时不报错，只给出前面一段
            Ok(len) if len == value.len() => return false,
            Ok(len) => _ = fsetxattr(to, name, &value[..len], XattrFlags::empty()),
            Err(Errno::RANGE) => return false,
            Err(_) => {}
        }
    }
    true
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn copy_attributes(_: &Path, _: &File) -> bool {
    true
}

fn create_beside(target: &Path) -> io::Result<(PathBuf, File)> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = target.parent().unwrap_or(Path::new("."));
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = dir.join(format!(".hac-{}-{seq}.tmp", std::process::id()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    Ok((temp.clone(), options.open(temp)?))
}

/// 换上新文件会不会改变原文件的其他属性：硬链接会断开，属主会变成当前用户
#[cfg(unix)]
fn is_replaceable(existing: &fs::Metadata, new: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    existing.is_file()
        && existing.nlink() == 1
        && (existing.uid(), existing.gid()) == (new.uid(), new.gid())
}

#[cfg(not(unix))]
fn is_replaceable(existing: &fs::Metadata, _: &fs::Metadata) -> bool {
    existing.is_file()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[cfg(target_os = "macos")]
    #[test]
    fn large_attributes_are_kept_whole() {
        use rustix::fs::{XattrFlags, getxattr, setxattr};
        let path = std::env::temp_dir().join(format!("hac-xattr-{}", std::process::id()));
        for name in ["com.apple.ResourceFork", "user.big"] {
            for size in [1_000, 100_000] {
                fs::write(&path, "old").unwrap();
                setxattr(&path, name, &vec![7; size], XattrFlags::empty()).unwrap();
                replace(&path, b"new").unwrap();
                assert_eq!(fs::read(&path).unwrap(), b"new");
                let kept = getxattr(&path, name, vec![0; 200_000].as_mut_slice()).unwrap();
                assert_eq!(kept, size, "{name}");
                fs::remove_file(&path).unwrap();
            }
        }
    }

    #[test]
    fn keeps_mode_links_and_refuses_read_only_files() {
        let dir = std::env::temp_dir().join(format!("happycode_atomic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let at = |name: &str| dir.join(name);
        let mode = |name: &str| fs::metadata(at(name)).unwrap().permissions().mode() & 0o777;
        let read = |name: &str| fs::read_to_string(at(name)).unwrap();

        replace(&at("run.sh"), b"1").unwrap();
        fs::set_permissions(at("run.sh"), fs::Permissions::from_mode(0o750)).unwrap();
        symlink("run.sh", at("link")).unwrap();
        replace(&at("link"), b"2").unwrap();
        assert_eq!((read("run.sh").as_str(), mode("run.sh")), ("2", 0o750));
        assert!(at("link").symlink_metadata().unwrap().is_symlink());

        fs::hard_link(at("run.sh"), at("hard")).unwrap();
        for content in ["longer", "3"] {
            replace(&at("hard"), content.as_bytes()).unwrap();
            assert_eq!(read("run.sh"), content);
        }

        fs::write(at("fixed"), "old").unwrap();
        fs::set_permissions(at("fixed"), fs::Permissions::from_mode(0o444)).unwrap();
        assert!(replace(&at("fixed"), b"new").is_err());
        assert_eq!(read("fixed"), "old");
        // 不留下临时文件
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 4);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn keeps_extended_attributes() {
        use rustix::fs::{XattrFlags, getxattr, setxattr};
        let path = std::env::temp_dir().join(format!("happycode_xattr_{}", std::process::id()));
        fs::write(&path, "1").unwrap();
        // 临时目录所在的文件系统可能不支持扩展属性
        if setxattr(&path, "user.hac.note", b"mine", XattrFlags::empty()).is_ok() {
            replace(&path, b"2").unwrap();
            let mut value = [0; 4];
            assert_eq!(getxattr(&path, "user.hac.note", &mut value), Ok(4));
            assert_eq!(&value, b"mine");
        }
        fs::remove_file(&path).unwrap();
    }
}
