use std::path::PathBuf;

#[test]
#[ignore = "needs URANIUM_TEST_IRON_SHARDS (an iron build's shard folder) and URANIUM_MAPS_DIR"]
fn iron_shard_steps_share_frames_and_report_invalid_labels_040_r26_047_r5() {
    let dir = PathBuf::from(std::env::var("URANIUM_TEST_IRON_SHARDS").expect("URANIUM_TEST_IRON_SHARDS"));
    let maps = uranium_env::maps::maps_dir().ok();
    let (mut labeled, mut invalid) = (0usize, 0usize);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(".bin.zst")).collect();
    files.sort();
    assert!(!files.is_empty());
    for f in files {
        let shard = uranium_replay::shard::read(&f).unwrap();
        for g in &shard.games {
            assert_eq!((g.meta.src.as_str(), g.meta.stage.as_str()), ("iron", "B"));
            let steps = &g.steps;
            assert_eq!(steps[0].raw_frame.frame, uranium_replay::label::GAME_START_FRAME);
            let mut groups = 0;
            for i in 0..steps.len() {
                let (s, l) = (&steps[i].raw_frame, &steps[i].action_label);
                assert_eq!(s.frame, l.frame, "step {i}: the label sits on its observation frame");
                if i > 0 && steps[i - 1].raw_frame.frame == s.frame {
                    assert_eq!(steps[i - 1].action_label.delay, 1, "step {i}");
                    assert!(s.events.is_empty(), "step {i}: events on the first step of the frame only");
                    let p = &steps[i - 1].raw_frame;
                    assert!(p.units == s.units && p.self_state == s.self_state && p.visibility == s.visibility, "step {i}: the shared observation");
                    groups += 1;
                } else if i > 0 {
                    let p = &steps[i - 1];
                    assert_eq!(s.frame, p.raw_frame.frame + p.action_label.delay, "step {i}: no gap");
                }
            }
            let pre = maps.as_deref().and_then(|d| uranium_env::maps::load_precompute(d, &g.meta.map_hash));
            let v = uranium_env::features::label::label_validity_with_memory(
                &g.game_info,
                uranium_env::maps::family_index(&g.meta.map_family),
                pre.as_ref(),
                g.meta.enemy_random,
                steps.iter().map(|s| (&s.raw_frame, &s.action_label, s.memory_action.as_deref())),
            )
            .unwrap();
            labeled += v.labeled;
            invalid += v.invalid;
            eprintln!(
                "{} {}: {} steps, {} shared-frame steps, last frame {}, invalid {}/{} ({:.2}%) {:?}, result {} ({})",
                &g.meta.replay_sha256[..12],
                g.meta.matchup,
                steps.len(),
                groups,
                steps.last().unwrap().raw_frame.frame,
                v.invalid,
                v.labeled,
                v.ratio() * 100.0,
                v.by_reason,
                g.meta.result,
                g.meta.result_source
            );
            assert!(!v.rejected());
        }
    }
    eprintln!("all: invalid {invalid}/{labeled} ({:.2}%)", invalid as f64 * 100.0 / labeled.max(1) as f64);
}
