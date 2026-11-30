use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use uranium_data::data::{GameStream, MapStore, ShardSource, StepSource};
use uranium_data::shard::{self, Shard, ShardGame, ShardHeader};
use uranium_data::testkit;
use uranium_env::features::augment::Sym;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Ordering::SeqCst) + l.size();
            PEAK.fetch_max(now, Ordering::SeqCst);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, size) };
        if !q.is_null() {
            if size >= l.size() {
                let now = LIVE.fetch_add(size - l.size(), Ordering::SeqCst) + size - l.size();
                PEAK.fetch_max(now, Ordering::SeqCst);
            } else {
                LIVE.fetch_sub(l.size() - size, Ordering::SeqCst);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn long(len: usize, tag: u32) -> ShardGame {
    let mut g = testkit::game();
    let base = g.steps.clone();
    g.steps = (0..len)
        .map(|k| {
            let mut s = base[k % base.len()].clone();
            let f = if k % 4 == 2 { (k as u32 - 1) * 8 + 1 } else { k as u32 * 8 };
            s.raw_frame.frame = f;
            s.action_label.frame = f;
            s.raw_frame.self_state.minerals = 400 + (k % 97) as i32;
            s
        })
        .collect();
    g.meta.src = "botgen".into();
    g.meta.replay_sha256 = format!("{tag:064x}");
    g
}

fn lane_peak(root: &std::path::Path, len: usize) -> (usize, u64) {
    let dir = root.join(format!("len{len}"));
    std::fs::create_dir_all(dir.join("p0")).unwrap();
    let file = dir.join("p0").join("shard_00000.bin.zst");
    shard::write(&file, &Shard { header: ShardHeader::default(), games: vec![long(len, 7)] }).unwrap();
    let packed = std::fs::metadata(&file).unwrap().len();
    let maps = MapStore::synthetic();
    let mut src = ShardSource::new(&dir).unwrap();
    let base = LIVE.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let h = src.next_game().unwrap().expect("a game");
    assert_eq!(h.len(), len);
    let mut s = GameStream::open(h, true, Sym::IDENTITY, &maps).unwrap().with_chain_start(&["botgen".to_string()]);
    let mut seen = 0;
    while s.remaining() > 0 {
        let (chunk, _) = s.next_chunk(16).unwrap();
        seen += chunk.len();
        drop(chunk);
        assert!(s.remaining() == 0 || s.buffered_bytes() > 0, "a streamed game in progress holds a decoder");
    }
    assert_eq!(seen, len);
    drop(s);
    drop(src);
    (PEAK.load(Ordering::SeqCst) - base, packed)
}

#[test]
fn lane_memory_does_not_grow_with_the_game_041_r32() {
    let root = std::env::temp_dir().join(format!("uranium-window-memory-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let short = lane_peak(&root, 40);
    let long = lane_peak(&root, 12_000);
    let step_bytes = postcard::to_stdvec(&testkit::game().steps[0]).unwrap().len();
    let whole_game = step_bytes * 12_000;
    let short_live = short.0 - short.1 as usize;
    let long_live = long.0 - long.1 as usize;
    assert!(long_live <= short_live + (1 << 20), "peak live bytes besides the compressed file: {short_live} for 40 steps, {long_live} for 12,000 steps (one encoded game is {whole_game})");
    eprintln!("peak live bytes besides the compressed file: {short_live} (40 steps), {long_live} (12,000 steps); one encoded game {whole_game}");
    assert!(whole_game > 4 * (1 << 20), "the long game would not stand out: {whole_game} bytes");
    std::fs::remove_dir_all(&root).ok();
}
