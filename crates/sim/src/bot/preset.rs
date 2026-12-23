use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptedPreset {
    Classic,
    Hesitant,
    Overcorrector,
    Tagger,
    Camper,
    Parkour,
}

impl ScriptedPreset {
    pub const ALL: [ScriptedPreset; 6] = [
        Self::Classic,
        Self::Hesitant,
        Self::Overcorrector,
        Self::Tagger,
        Self::Camper,
        Self::Parkour,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Hesitant => "hesitant",
            Self::Overcorrector => "overcorrector",
            Self::Tagger => "tagger",
            Self::Camper => "camper",
            Self::Parkour => "parkour",
        }
    }
    pub fn knobs(self) -> ScriptedKnobs {
        let mut k = ScriptedKnobs::default();
        match self {
            Self::Classic => {}
            Self::Hesitant => {
                k.fire_delay_min_ms = 250;
                k.fire_delay_max_ms = 650;
                k.burst_ms = 250;
                k.burst_pause_ms = 350;
            }
            Self::Overcorrector => {
                k.aim_gain = 0.65;
                k.aim_lead = -0.65;
                k.overshoot = 1.3;
                k.aim_noise_deg = 0.4;
            }
            Self::Tagger => {
                k.engage_mode = TAG;
                k.flee_ms = 1800;
                k.move_jump_rate = 0.07;
                k.move_slide_rate = 0.12;
            }
            Self::Camper => {
                k.engage_mode = HOLD;
                k.hold_relocate_ms = 8000;
                k.hold_scan_deg = 70.0;
            }
            Self::Parkour => {
                k.aim_gain = 0.85;
                k.aim_lead = -0.25;
                k.fire_delay_min_ms = 100;
                k.fire_delay_max_ms = 250;
                k.ads_chance = 0.15;
                k.move_jump_rate = 0.17;
                k.move_slide_rate = 0.22;
                k.move_traverse_bias = 0.85;
                k.strafe_while_firing = 0.8;
            }
        }
        k
    }
}

/// Jitter ranges every fighting preset shares (DECISIONS, "Scripted
/// jitter"): each contains classic's value, so a jittered classic can gain
/// hesitation, bursts, noise and movement flourishes.
const COMMON_RANGES: &[(&str, f64, f64)] = &[
    ("fire_delay_min_ms", 0.0, 250.0),
    ("fire_delay_max_ms", 0.0, 600.0),
    ("burst_ms", 0.0, 400.0),
    ("burst_pause_ms", 0.0, 400.0),
    ("aim_gain", 0.7, 1.2),
    ("aim_noise_deg", 0.0, 1.0),
    ("ads_chance", 0.3, 1.0),
    ("move_jump_rate", 0.0, 0.1),
    ("move_slide_rate", 0.0, 0.1),
    ("strafe_while_firing", 0.0, 0.5),
];

impl ScriptedPreset {
    /// Per-knob jitter ranges: the common ones, replaced or extended by the
    /// preset's own. Each range contains the preset's value.
    pub fn jitter_ranges(self) -> Vec<(&'static str, f64, f64)> {
        let own: &[(&str, f64, f64)] = match self {
            Self::Classic => &[],
            Self::Hesitant => &[
                ("fire_delay_min_ms", 200.0, 500.0),
                ("fire_delay_max_ms", 500.0, 1100.0),
                ("burst_ms", 150.0, 400.0),
                ("burst_pause_ms", 200.0, 600.0),
            ],
            Self::Overcorrector => &[
                ("aim_gain", 0.4, 0.7),
                ("aim_lead", -0.9, -0.4),
                ("overshoot", 0.9, 1.6),
                ("aim_noise_deg", 0.2, 0.8),
            ],
            Self::Tagger => &[
                ("flee_ms", 1200.0, 2600.0),
                ("move_jump_rate", 0.03, 0.12),
                ("move_slide_rate", 0.06, 0.2),
            ],
            Self::Camper => &[
                ("hold_relocate_ms", 5000.0, 12000.0),
                ("hold_scan_deg", 40.0, 100.0),
            ],
            Self::Parkour => &[
                ("aim_gain", 0.6, 0.9),
                ("aim_lead", -0.4, -0.1),
                ("fire_delay_min_ms", 50.0, 200.0),
                ("fire_delay_max_ms", 150.0, 400.0),
                ("ads_chance", 0.0, 0.4),
                ("move_jump_rate", 0.1, 0.25),
                ("move_slide_rate", 0.15, 0.3),
                ("move_traverse_bias", 0.6, 1.0),
                ("strafe_while_firing", 0.5, 1.0),
            ],
        };
        let mut ranges: Vec<_> = COMMON_RANGES
            .iter()
            .filter(|c| own.iter().all(|o| o.0 != c.0))
            .copied()
            .collect();
        ranges.extend_from_slice(own);
        ranges
    }
}

pub(super) const TAG: u32 = 1;
pub(super) const HOLD: u32 = 2;

// Keep the public fields, recording order and validation bounds together.
macro_rules! knobs {
    ($($key:ident: $ty:ty = $default:expr, $lo:literal ..= $hi:literal; )*) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct ScriptedKnobs {
            $(
                #[doc = concat!("Inclusive range ", stringify!($lo), " to ", stringify!($hi))]
                pub $key: $ty,
            )*
        }

        impl Default for ScriptedKnobs {
            fn default() -> Self {
                Self { $($key: $default,)* }
            }
        }

        impl ScriptedKnobs {
            pub fn values(self) -> [(&'static str, f64); 22] {
                [ $((stringify!($key), f64::from(self.$key)),)* ]
            }

            pub fn with_overrides(&self, kv: &[(String, f64)]) -> Result<Self, String> {
                let mut k = *self;
                for (i, (name, value)) in kv.iter().enumerate() {
                    let value = *value;
                    if kv[..i].iter().any(|(n, _)| n == name) {
                        return Err(format!("duplicate scripted knob {name}"));
                    }
                    match name.as_str() {
                        $(stringify!($key) => {
                            if !($lo..=$hi).contains(&value) || f64::from(value as $ty) != value {
                                return Err(format!("invalid {name}={value}, expected {} in {}..={}",
                                    stringify!($ty), $lo, $hi));
                            }
                            k.$key = value as $ty;
                        },)*
                        _ => return Err(format!("unknown scripted knob {name}")),
                    }
                }
                if k.fire_delay_min_ms > k.fire_delay_max_ms {
                    return Err("fire_delay_min_ms exceeds fire_delay_max_ms".into());
                }
                Ok(k)
            }

            /// Jitter for `preset` at `amount` in [0, 1]: a knob with a
            /// preset range moves from its value toward a uniform draw from
            /// the range (the whole range at amount 1); any other nonzero
            /// knob is scaled by a factor in `1 ± amount`. Mode and the
            /// five-tag threshold stay fixed.
            pub fn jitter(&self, preset: ScriptedPreset, rng: &mut Rng, amount: f64) -> Self {
                let mut k = *self;
                if !amount.is_finite() || amount <= 0.0 {
                    return k;
                }
                let amount = amount.min(1.0);
                let ranges = preset.jitter_ranges();
                $(
                    let name = stringify!($key);
                    let v = f64::from(k.$key);
                    let x = if let Some(&(_, lo, hi)) = ranges.iter().find(|r| r.0 == name) {
                        Some(v + amount * (rng.randf_range(lo, hi) - v))
                    } else if v != 0.0 && !matches!(name, "engage_mode" | "tags_to_hunt" | "passive" | "turn_bins") {
                        Some(v * (1.0 + amount * rng.randf_range(-1.0, 1.0)))
                    } else {
                        None
                    };
                    if let Some(x) = x {
                        let x = x.clamp($lo, $hi);
                        k.$key = if stringify!($ty) == "u32" { x.round() } else { x } as $ty;
                    }
                )*
                if k.fire_delay_min_ms > k.fire_delay_max_ms {
                    std::mem::swap(&mut k.fire_delay_min_ms, &mut k.fire_delay_max_ms);
                }
                k
            }
        }
    }
}

// Timing in ms. Movement rates are probabilities per eligible decision.
// engage_mode: fight 0, tag 1, hold 2. The hunt threshold is fixed.
knobs! {
    passive: u32 = 0, 0.0..=1.0;
    turn_bins: u32 = 10, 0.0..=10.0;
    fire_cone_deg: f64 = 1.5, 0.0..=45.0;
    fire_delay_min_ms: u32 = 0, 0.0..=5000.0;
    fire_delay_max_ms: u32 = 0, 0.0..=5000.0;
    burst_ms: u32 = 0, 0.0..=5000.0;
    burst_pause_ms: u32 = 0, 0.0..=5000.0;
    aim_gain: f64 = 1.0, 0.0..=2.0;
    aim_lead: f64 = 0.0, -2.0..=2.0;
    overshoot: f64 = 0.0, 0.0..=3.0;
    aim_noise_deg: f64 = 0.0, 0.0..=15.0;
    ads_chance: f64 = 1.0, 0.0..=1.0;
    engage_mode: u32 = 0, 0.0..=2.0;
    tag_range_m: f64 = 1.5, 0.5..=5.0;
    tags_to_hunt: u32 = 5, 5.0..=5.0;
    flee_ms: u32 = 0, 0.0..=10000.0;
    hold_relocate_ms: u32 = 0, 0.0..=60000.0;
    hold_scan_deg: f64 = 0.0, 0.0..=180.0;
    move_jump_rate: f64 = 0.0, 0.0..=1.0;
    move_slide_rate: f64 = 0.0, 0.0..=1.0;
    move_traverse_bias: f64 = 0.0, 0.0..=1.0;
    strafe_while_firing: f64 = 0.0, 0.0..=1.0;
}
