use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use uranium_data::shard::ShardWriter;
use uranium_data::shard::testkit::game;

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("uranium-train-manifest-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn fixture(root: &Path) -> (PathBuf, Vec<PathBuf>) {
    let shards = root.join("shards");
    let mut written = Vec::new();
    for (part, games) in [("p00", 1..=3), ("p01", 4..=5)] {
        let mut w = ShardWriter::new(shards.join(part), root.join("local"), 0, 1).unwrap();
        for n in games {
            w.add(game(n)).unwrap();
        }
        written.extend(w.written.iter().map(|(p, _)| p.clone()));
    }
    (shards, written)
}

fn manifest(dir: &Path, jobs: Option<&str>) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_uranium-train"));
    c.arg("manifest").arg(dir);
    if let Some(j) = jobs {
        c.args(["--jobs", j]);
    }
    c.output().unwrap()
}

fn manifest_bytes(dir: &Path, jobs: Option<&str>) -> Vec<u8> {
    let _ = std::fs::remove_file(dir.join("manifest.json"));
    let out = manifest(dir, jobs);
    assert!(out.status.success(), "jobs {jobs:?}: {}", String::from_utf8_lossy(&out.stderr));
    std::fs::read(dir.join("manifest.json")).unwrap()
}

#[test]
fn manifest_same_for_any_jobs_040_r17_047_ac12() {
    let root = tmp_dir("same");
    let (shards, _) = fixture(&root);
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let big = (cpus + 3).to_string();
    let default = manifest_bytes(&shards, None);
    assert_eq!(manifest_bytes(&shards, Some("1")), default);
    assert_eq!(manifest_bytes(&shards, Some(&big)), default);
    let m: serde_json::Value = serde_json::from_slice(&default).unwrap();
    assert_eq!(m["files"].as_object().unwrap().len(), 5);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn manifest_lists_every_bad_shard_for_any_jobs_040_r17_047_ac12() {
    let root = tmp_dir("bad");
    let (shards, written) = fixture(&root);
    for p in [&written[0], &written[3]] {
        let b = std::fs::read(p).unwrap();
        std::fs::write(p, &b[..b.len() / 2]).unwrap();
    }
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let big = (cpus + 3).to_string();
    let mut first: Option<String> = None;
    for jobs in [None, Some("1"), Some(big.as_str())] {
        let out = manifest(&shards, jobs);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        match &first {
            None => first = Some(err.clone()),
            Some(f) => assert_eq!(&err, f, "jobs {jobs:?}"),
        }
        assert!(!out.status.success(), "jobs {jobs:?}");
        assert!(err.contains("2 of 5 shards"), "jobs {jobs:?}: {err}");
        for p in [&written[0], &written[3]] {
            assert!(err.contains(&p.display().to_string()), "jobs {jobs:?}: {err}");
        }
        assert!(!shards.join("manifest.json").exists(), "jobs {jobs:?}");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn manifest_rejects_zero_jobs_040_r17_047_ac12() {
    let root = tmp_dir("zero");
    let (shards, _) = fixture(&root);
    let out = manifest(&shards, Some("0"));
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--jobs"), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!shards.join("manifest.json").exists());
    let out = Command::new(env!("CARGO_BIN_EXE_uranium-train")).arg("manifest").arg(&shards).args(["--verify", "--jobs", "1"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--verify"), "{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&root).ok();
}
