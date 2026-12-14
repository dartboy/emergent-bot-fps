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
        ScriptedKnobs {
            fire_cone_deg: 1.5,
            aim_gain: 1.0,
            tag_range_m: 1.5,
            tags_to_hunt: 5,
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScriptedKnobs {
    pub fire_cone_deg: f64,
    pub fire_delay_min_ms: u32,
    pub fire_delay_max_ms: u32,
    pub burst_ms: u32,
    pub burst_pause_ms: u32,
    pub aim_gain: f64,
    pub aim_lead: f64,
    pub overshoot: f64,
    pub aim_noise_deg: f64,
    pub ads_chance: f64,
    pub engage_mode: u32,
    pub tag_range_m: f64,
    pub tags_to_hunt: u32,
    pub flee_ms: u32,
    pub hold_relocate_ms: u32,
    pub hold_scan_deg: f64,
    pub move_jump_rate: f64,
    pub move_slide_rate: f64,
    pub move_traverse_bias: f64,
    pub strafe_while_firing: f64,
}

// Phase 0: every preset uses unchanged classic logits and consumes no extra RNG.
impl ScriptedKnobs {
    pub fn jitter(&self, _rng: &mut Rng, _amount: f64) -> ScriptedKnobs {
        *self
    }
    pub fn with_overrides(&self, _kv: &[(String, f64)]) -> Result<ScriptedKnobs, String> {
        Ok(*self)
    }
    pub fn values(self) -> [(&'static str, f64); 20] {
        [
            ("fire_cone_deg", f64::from(self.fire_cone_deg)),
            ("fire_delay_min_ms", f64::from(self.fire_delay_min_ms)),
            ("fire_delay_max_ms", f64::from(self.fire_delay_max_ms)),
            ("burst_ms", f64::from(self.burst_ms)),
            ("burst_pause_ms", f64::from(self.burst_pause_ms)),
            ("aim_gain", f64::from(self.aim_gain)),
            ("aim_lead", f64::from(self.aim_lead)),
            ("overshoot", f64::from(self.overshoot)),
            ("aim_noise_deg", f64::from(self.aim_noise_deg)),
            ("ads_chance", f64::from(self.ads_chance)),
            ("engage_mode", f64::from(self.engage_mode)),
            ("tag_range_m", f64::from(self.tag_range_m)),
            ("tags_to_hunt", f64::from(self.tags_to_hunt)),
            ("flee_ms", f64::from(self.flee_ms)),
            ("hold_relocate_ms", f64::from(self.hold_relocate_ms)),
            ("hold_scan_deg", f64::from(self.hold_scan_deg)),
            ("move_jump_rate", f64::from(self.move_jump_rate)),
            ("move_slide_rate", f64::from(self.move_slide_rate)),
            ("move_traverse_bias", f64::from(self.move_traverse_bias)),
            ("strafe_while_firing", f64::from(self.strafe_while_firing)),
        ]
    }
}
