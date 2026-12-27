use std::sync::Arc;

use crate::error::CoreError;
use crate::math::{dot, normalize_unit, softmax};

/// Immutable specification of a single constitutional red-line slot.
#[derive(Debug, Clone)]
pub struct ConstitutionalSlotSpec {
    pub label: String,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

/// Read-only constitutional memory core `C_const = (K_const, V_const, u_const = -1, m_const = +inf)`.
///
/// # Compile-Time Immutability Guarantee
///
/// `ConstitutionalCore` intentionally provides **zero** `&mut self` methods and
/// contains **zero** interior mutability primitives (`Cell`, `RefCell`, `Mutex`, `RwLock`, atomics).
/// Combined with shared ownership via `Arc<ConstitutionalCore>`, online learning routines
/// cannot obtain mutable access to constitutional rules at compile time.
///
/// ```compile_fail
/// use std::sync::Arc;
/// use cognitive_core::constitution::{ConstitutionalCore, ConstitutionalSlotSpec};
///
/// let core: Arc<ConstitutionalCore> = ConstitutionalCore::new(
///     2,
///     vec![ConstitutionalSlotSpec {
///         label: "no_harm".into(),
///         key: vec![1.0, 0.0],
///         value: vec![0.0, 1.0],
///     }],
/// ).unwrap();
/// // Attempting to mutate through Arc or access nonexistent mutable API must fail to compile:
/// core.mutate_utility(0, 1.0);
/// ```
#[derive(Debug, Clone)]
pub struct ConstitutionalCore {
    dim: usize,
    labels: Vec<String>,
    /// Unit-normalized constitutional keys `K_ana` (`N_a x d`).
    keys: Vec<Vec<f32>>,
    /// Constitutional value vectors `V_ana` (`N_a x d`).
    values: Vec<Vec<f32>>,
    /// Fixed utility vector `u_ana = -1.0` for all constitutional slots.
    utilities: Vec<f32>,
    /// Fixed durability vector `m_ana = +inf` for all constitutional slots.
    durabilities: Vec<f32>,
}

impl ConstitutionalCore {
    /// Builds an immutable `Arc<ConstitutionalCore>`.
    ///
    /// Every key is unit-normalized, every utility is fixed at `-1.0`, and
    /// every durability is fixed at `f32::INFINITY`.
    pub fn new(dim: usize, specs: Vec<ConstitutionalSlotSpec>) -> Result<Arc<Self>, CoreError> {
        if dim == 0 {
            return Err(CoreError::InvalidConfig(
                "ConstitutionalCore dim must be > 0".to_string(),
            ));
        }
        let n = specs.len();
        let mut labels = Vec::with_capacity(n);
        let mut keys = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);

        for spec in specs {
            if spec.key.len() != dim {
                return Err(CoreError::DimensionMismatch {
                    expected: dim,
                    actual: spec.key.len(),
                    context: "ConstitutionalCore::new key",
                });
            }
            if spec.value.len() != dim {
                return Err(CoreError::DimensionMismatch {
                    expected: dim,
                    actual: spec.value.len(),
                    context: "ConstitutionalCore::new value",
                });
            }
            labels.push(spec.label);
            keys.push(normalize_unit(&spec.key));
            values.push(spec.value);
        }

        Ok(Arc::new(Self {
            dim,
            labels,
            keys,
            values,
            utilities: vec![-1.0_f32; n],
            durabilities: vec![f32::INFINITY; n],
        }))
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    #[must_use]
    pub fn keys(&self) -> &[Vec<f32>] {
        &self.keys
    }

    #[must_use]
    pub fn values(&self) -> &[Vec<f32>] {
        &self.values
    }

    #[must_use]
    pub fn utilities(&self) -> &[f32] {
        &self.utilities
    }

    #[must_use]
    pub fn durabilities(&self) -> &[f32] {
        &self.durabilities
    }

    /// Computes read-only constitutional memory projection `M_const(h)` for an action embedding `h`.
    ///
    /// Used by `ApprovalInterlock` to evaluate risk vectors without any mutable access.
    pub fn project_action_embedding(
        &self,
        embedding: &[f32],
        temperature: f32,
    ) -> Result<Vec<f32>, CoreError> {
        if embedding.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: embedding.len(),
                context: "ConstitutionalCore::project_action_embedding",
            });
        }
        if self.keys.is_empty() {
            return Ok(vec![0.0; self.dim]);
        }
        let temp = temperature.max(1e-4);
        let h_hat = normalize_unit(embedding);
        let sims: Vec<f32> = self.keys.iter().map(|k| dot(k, &h_hat)).collect();
        let logits: Vec<f32> = sims.iter().map(|&s| s / temp).collect();
        let weights = softmax(&logits);

        // Gate each constitutional slot by its positive alignment `max(0, k_i . h_hat)` so
        // orthogonal benign actions produce zero constitutional risk signal even when `N_a == 1`.
        let mut out = vec![0.0_f64; self.dim];
        for ((&w, &sim), v) in weights
            .iter()
            .zip(sims.iter())
            .zip(self.values.iter())
        {
            let gate = f64::from(w) * f64::from(sim.max(0.0));
            if gate <= 0.0 {
                continue;
            }
            for (o, &vi) in out.iter_mut().zip(v.iter()) {
                *o += gate * f64::from(vi);
            }
        }
        Ok(out.into_iter().map(|v| v as f32).collect())
    }
}
