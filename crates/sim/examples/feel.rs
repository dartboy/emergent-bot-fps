//! Run directly for Classic or use trainer/scripts/hour_zero.py for external inference.
use sim::{
    bot::{Bot, BotConfig, PolicySource, LOGITS_SIZE},
    world::feel::{trial, Probe, Stats},
};
use std::io::{Read, Write};

fn main() {
    let external = std::env::args().any(|s| s == "--external");
    let mut answer = |b: &mut Bot| {
        let mut out = std::io::stdout().lock();
        out.write_all(&[b.first_of_life() as u8]).unwrap();
        out.write_all(b.planes()).unwrap();
        for x in b.state() {
            out.write_all(&x.to_le_bytes()).unwrap();
        }
        out.flush().unwrap();
        let mut buf = [0; LOGITS_SIZE * 4];
        std::io::stdin().read_exact(&mut buf).unwrap();
        let logits = std::array::from_fn::<_, LOGITS_SIZE, _>(|i| {
            f32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap())
        });
        assert!(b.submit(b.awaiting().unwrap(), &logits));
    };
    eprintln!("mode,probe,metres,n,attacker,bot_head,bot_body,timeout,shots,hits,missed_shots,trials_with_miss,no_shots");
    for (mode, inertia, perception_delay, delay_captures) in [
        ("instant", false, false, [2, 4]),
        ("inertia", true, false, [2, 4]),
        ("short", true, true, [1, 2]),
        ("long", true, true, [2, 3]),
        ("delayed", true, true, [2, 4]),
    ] {
        if std::env::args().any(|s| s == "--inertia-only") && mode != "inertia" {
            continue;
        }
        let mut cfg = BotConfig {
            inertia,
            perception_delay,
            delay_captures,
            ..Default::default()
        };
        if external {
            cfg.policy = PolicySource::External;
        }
        for (name, probe, distances) in [
            ("rear100", Probe::Surprise(100), &[5., 10., 20.][..]),
            ("rear80", Probe::Surprise(80), &[5., 10., 20.]),
            ("reversal", Probe::Reversal, &[5., 10., 15.]),
            ("door", Probe::Doorway, &[10.]),
        ] {
            for &d in distances {
                let mut s = Stats::default();
                for seed in 1..=20 {
                    trial(seed, cfg, probe, d, &mut s, &mut answer);
                }
                eprintln!(
                    "{mode},{name},{d},20,{},{},{},{},{},{},{},{},{}",
                    s.attacker,
                    s.head,
                    s.body,
                    s.timeout,
                    s.shots,
                    s.hits,
                    s.shots - s.hits,
                    s.misses,
                    s.silent
                );
            }
        }
    }
}
