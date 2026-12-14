//! `World::raycast_from` (the sensor's culled raycast) equals `World::raycast`
//! bit for bit, on the arena and generated maps, from many origins.

use sim::rng::{Rng, StreamKind};
use sim::{MapSpec, Side, Vec3, World, WorldConfig};

#[test]
fn culled_raycast_is_identical() {
    let maps = [
        MapSpec::Arena,
        MapSpec::Generated {
            profile: Default::default(),
            pair_mode: Default::default(),
            map_seed: 1,
            player_side: Side::A,
        },
        MapSpec::Generated {
            profile: Default::default(),
            pair_mode: Default::default(),
            map_seed: 3,
            player_side: Side::B,
        },
        MapSpec::Generated {
            profile: Default::default(),
            pair_mode: Default::default(),
            map_seed: 0xdead_beef,
            player_side: Side::A,
        },
    ];
    let mut rng = Rng::stream(5, StreamKind::PolicyRandom, 99);
    let mut hits = 0;
    for map in maps {
        let w = World::new(WorldConfig {
            map,
            ..Default::default()
        });
        for o in 0..60 {
            // Origins from pawn eyes and random points inside and above the level.
            let from = if o < w.pawns().len() {
                w.pawns()[o].eye_position()
            } else {
                Vec3::new(
                    rng.randf_range(-35.0, 35.0),
                    rng.randf_range(0.2, 6.0),
                    rng.randf_range(-35.0, 35.0),
                )
            };
            let origin = w.ray_origin(from);
            for _ in 0..400 {
                let dir = Vec3::new(
                    rng.randf_range(-1.0, 1.0),
                    rng.randf_range(-1.0, 1.0),
                    rng.randf_range(-1.0, 1.0),
                );
                if dir.length() < 1e-3 {
                    continue;
                }
                let dir = dir.normalized();
                for max_t in [200.0, 7.5] {
                    let exclude = (o < w.pawns().len()).then_some(o);
                    let a = w.raycast(from, dir, max_t, exclude);
                    let b = w.raycast_from(&origin, dir, max_t, exclude);
                    assert_eq!(a, b, "map {map:?} from {from:?} dir {dir:?}");
                    hits += a.is_some() as usize;
                }
            }
        }
    }
    assert!(hits > 10_000, "{hits}");
}
