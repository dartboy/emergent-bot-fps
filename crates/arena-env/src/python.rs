//! Python extension module `arena_env._native` (feature `python`, built by
//! maturin). The pure-Python wrapper in `python/arena_env` allocates the
//! numpy buffers once; `step` writes straight into them with the GIL
//! released, so nothing is copied between Rust and Python.

use crate::{EnvConfig, Outputs, VecEnv};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(name = "NativeEnv", module = "arena_env._native")]
struct NativeEnv {
    env: VecEnv,
}

/// The output arrays, in `Outputs` order.
#[allow(clippy::too_many_arguments)]
fn with_outputs<R>(
    vision: &mut PyReadwriteArrayDyn<f32>,
    state: &mut PyReadwriteArrayDyn<f32>,
    valid: &mut PyReadwriteArrayDyn<u8>,
    first: &mut PyReadwriteArrayDyn<u8>,
    reward: &mut PyReadwriteArrayDyn<f32>,
    done: &mut PyReadwriteArrayDyn<u8>,
    acted: &mut PyReadwriteArrayDyn<u8>,
    act_move: &mut PyReadwriteArrayDyn<f32>,
    act_look: &mut PyReadwriteArrayDyn<i32>,
    act_marker: &mut PyReadwriteArrayDyn<u8>,
    act_buttons: &mut PyReadwriteArrayDyn<u8>,
    diag: &mut PyReadwriteArrayDyn<f32>,
    f: impl FnOnce(Outputs) -> R,
) -> PyResult<R> {
    Ok(f(Outputs {
        vision: vision.as_slice_mut().map_err(err)?,
        state: state.as_slice_mut().map_err(err)?,
        valid: valid.as_slice_mut().map_err(err)?,
        first: first.as_slice_mut().map_err(err)?,
        reward: reward.as_slice_mut().map_err(err)?,
        done: done.as_slice_mut().map_err(err)?,
        acted: acted.as_slice_mut().map_err(err)?,
        act_move: act_move.as_slice_mut().map_err(err)?,
        act_look: act_look.as_slice_mut().map_err(err)?,
        act_marker: act_marker.as_slice_mut().map_err(err)?,
        act_buttons: act_buttons.as_slice_mut().map_err(err)?,
        diag: diag.as_slice_mut().map_err(err)?,
    }))
}

fn check(env: &VecEnv, o: &Outputs) -> PyResult<()> {
    use sim::bot::{action::BUTTON_COUNT, STATE_SIZE, VISION_SIZE};
    let s = env.slots();
    let ok = o.vision.len() == s * VISION_SIZE
        && o.state.len() == s * STATE_SIZE
        && o.valid.len() == s
        && o.first.len() == s
        && o.reward.len() == s
        && o.done.len() == s
        && o.acted.len() == s
        && o.act_move.len() == s * 2
        && o.act_look.len() == s * 2
        && o.act_marker.len() == s
        && o.act_buttons.len() == s * BUTTON_COUNT
        && o.diag.len() == s * crate::DIAG_SIZE;
    if ok {
        Ok(())
    } else {
        Err(err(
            "output buffers have the wrong sizes for this env (use arena_env.ArenaEnv)",
        ))
    }
}

#[pymethods]
impl NativeEnv {
    #[new]
    fn new(config_json: &str) -> PyResult<Self> {
        let config = EnvConfig::from_json(config_json).map_err(err)?;
        Ok(NativeEnv {
            env: VecEnv::new(config).map_err(err)?,
        })
    }

    /// JSON: contract versions, shapes, look bins and the resolved config.
    fn spec_json(&self) -> String {
        self.env.spec_json()
    }

    #[getter]
    fn slots(&self) -> usize {
        self.env.slots()
    }

    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        py: Python<'_>,
        mut vision: PyReadwriteArrayDyn<f32>,
        mut state: PyReadwriteArrayDyn<f32>,
        mut valid: PyReadwriteArrayDyn<u8>,
        mut first: PyReadwriteArrayDyn<u8>,
        mut reward: PyReadwriteArrayDyn<f32>,
        mut done: PyReadwriteArrayDyn<u8>,
        mut acted: PyReadwriteArrayDyn<u8>,
        mut act_move: PyReadwriteArrayDyn<f32>,
        mut act_look: PyReadwriteArrayDyn<i32>,
        mut act_marker: PyReadwriteArrayDyn<u8>,
        mut act_buttons: PyReadwriteArrayDyn<u8>,
        mut diag: PyReadwriteArrayDyn<f32>,
    ) -> PyResult<()> {
        let env = &mut self.env;
        with_outputs(
            &mut vision,
            &mut state,
            &mut valid,
            &mut first,
            &mut reward,
            &mut done,
            &mut acted,
            &mut act_move,
            &mut act_look,
            &mut act_marker,
            &mut act_buttons,
            &mut diag,
            |o| -> PyResult<()> {
                check(env, &o)?;
                py.detach(|| env.reset(o));
                Ok(())
            },
        )?
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArrayDyn<f32>,
        mut vision: PyReadwriteArrayDyn<f32>,
        mut state: PyReadwriteArrayDyn<f32>,
        mut valid: PyReadwriteArrayDyn<u8>,
        mut first: PyReadwriteArrayDyn<u8>,
        mut reward: PyReadwriteArrayDyn<f32>,
        mut done: PyReadwriteArrayDyn<u8>,
        mut acted: PyReadwriteArrayDyn<u8>,
        mut act_move: PyReadwriteArrayDyn<f32>,
        mut act_look: PyReadwriteArrayDyn<i32>,
        mut act_marker: PyReadwriteArrayDyn<u8>,
        mut act_buttons: PyReadwriteArrayDyn<u8>,
        mut diag: PyReadwriteArrayDyn<f32>,
    ) -> PyResult<()> {
        let logits = logits.as_slice().map_err(err)?;
        if logits.len() != self.env.slots() * sim::bot::LOGITS_SIZE {
            return Err(err("logits must be float32 [slots, 64]"));
        }
        let env = &mut self.env;
        with_outputs(
            &mut vision,
            &mut state,
            &mut valid,
            &mut first,
            &mut reward,
            &mut done,
            &mut acted,
            &mut act_move,
            &mut act_look,
            &mut act_marker,
            &mut act_buttons,
            &mut diag,
            |o| -> PyResult<()> {
                check(env, &o)?;
                py.detach(|| env.step(logits, o));
                Ok(())
            },
        )?
    }

    /// Record world `world`'s next episode; `meta_json` is stored under
    /// `training`.
    fn record_next(&mut self, world: usize, meta_json: &str) -> PyResult<()> {
        if world >= self.env.worlds() {
            return Err(err(format!("no world {world}")));
        }
        let meta = serde_json::from_str(meta_json).map_err(err)?;
        self.env.record_next(world, meta);
        Ok(())
    }

    /// Switch an actor slot's policy in one world from its next episode on.
    fn set_policy(
        &mut self,
        world: usize,
        actor: usize,
        policy: &str,
        temperature: f64,
        assignment_id: Option<u64>,
    ) -> PyResult<()> {
        self.queue_policy(world, actor, policy, temperature, assignment_id, None, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_policy(
        &mut self,
        world: usize,
        actor: usize,
        policy: &str,
        temperature: f64,
        assignment_id: Option<u64>,
        knobs: Option<std::collections::BTreeMap<String, f64>>,
        jitter: f64,
    ) -> PyResult<()> {
        let spec = crate::ActorSpec {
            policy: policy.into(),
            temperature,
            knobs,
            jitter,
        };
        self.env
            .queue_policy(world, actor, spec, assignment_id)
            .map_err(err)
    }

    /// Per world: the running episode and its assignment per actor slot.
    fn active_ids(&self) -> Vec<(u64, Vec<u64>)> {
        self.env
            .arenas()
            .iter()
            .map(|a| (a.episode(), a.assignment_ids.clone()))
            .collect()
    }

    fn set_scenario_weights(
        &mut self,
        weights: std::collections::BTreeMap<String, f64>,
    ) -> PyResult<()> {
        self.env.set_scenario_weights(weights).map_err(err)
    }
    fn active_scenarios(&self) -> Vec<String> {
        self.env
            .arenas()
            .iter()
            .map(|a| a.scenario_id().to_owned())
            .collect()
    }
    fn set_reward_weights(&mut self, patch: &str) -> PyResult<()> {
        self.env
            .set_reward_weights(serde_json::from_str(patch).map_err(err)?)
            .map_err(err)
    }

    /// Finished episodes since the last call, as a JSON list.
    fn take_episodes_json(&mut self) -> String {
        serde_json::to_string(&self.env.take_episodes()).unwrap()
    }

    /// Finished recordings since the last call: (world, episode, JSON text).
    fn take_recordings(&mut self) -> Vec<(usize, u64, String)> {
        self.env.take_recordings()
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEnv>()?;
    m.add("SIM_VERSION", sim::SIM_VERSION)?;
    Ok(())
}
