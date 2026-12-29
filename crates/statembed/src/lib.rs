//! `statembed`: Fast, lightweight static text embeddings.
//!
//! This library loads the static embedding models of MinishLab (`potion`, `blink`):
//! `f32` weights in the Safetensors format and a `tokenizer.json` with either a
//! WordPiece or a Unigram tokenizer. Embeddings are produced via mean-pooling over
//! token-level vectors and can optionally be L2-normalized.
//!
//! Texts are embedded in batches. With the `rayon` feature (on by default), the texts of
//! each batch are tokenized and pooled in parallel; without it, one after the other.
//!
//! The unknown token of a WordPiece tokenizer is removed before pooling. The model file is
//! memory-mapped, and it must not be modified while the model is loaded.
//!
//! # Example
//! ```ignore
//! use statembed::StaticEmbedding;
//!
//! let mut model = StaticEmbedding::from_dir("./my-model", Some(true), None, None).unwrap();
//! let embedding = model.embed_text("hello world").unwrap();
//! let embeddings = model.embed_texts(&["hello world", "goodbye world"], None).unwrap();
//! ```

use crate::errors::TokenizationError;
use crate::load::TensorBytes;
use crate::tokenizer::Tokenizer;
#[cfg(feature = "hf-hub")]
use hf_hub::{HFClient, RepoTypeModel};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "hf-hub")]
use std::sync::OnceLock;
#[cfg(feature = "simd")]
use wide::f32x8;

use crate::{
    errors::{EmbedError, InvalidModelOrPathError, LoadError},
    load::{TensorDetails, load_safetensors_file},
};

pub mod errors;
mod load;
mod tokenizer;

/// Default size (in bytes) of the decoded `f32` table (vocabulary x dimensions x 4)
/// below which the whole model is decoded at load time (256 MB).
pub const DEFAULT_EAGER_LOADING_THRESHOLD: u64 = 256 * 1024 * 1024;
/// Default number of texts that are tokenized and pooled together.
pub const DEFAULT_BATCH_SIZE: usize = 16;
/// Files that are downloaded when fetching a model from the Hugging Face Hub.
#[cfg(feature = "hf-hub")]
pub const DOWNLOAD_FILES: &[&str] = &["model.safetensors", "tokenizer.json"];
/// Global cache directory for models downloaded from the Hugging Face Hub.
#[cfg(feature = "hf-hub")]
pub static HF_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Returns the global Hugging Face cache directory
/// for statembed (`~/.statembed`)
#[cfg(feature = "hf-hub")]
pub fn hf_cache_dir() -> &'static PathBuf {
    HF_CACHE_DIR.get_or_init(|| {
        dirs::home_dir()
            .expect("No home dir could be found for the current environment")
            .join(".statembed")
    })
}

/// Decodes one row of little-endian `f32` values and appends them to `values`.
fn decode_row_into(row: &[u8], values: &mut Vec<f32>) {
    values.extend(
        row.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c)),
    );
}

/// SIMD elementwise accumulate: `acc[..] += src[..]`, scalar remainder tail.
#[cfg(feature = "simd")]
fn simd_add_into(acc: &mut [f32], src: &[f32]) {
    let len = acc.len();
    let mut i = 0;
    while i + 8 <= len {
        let a = f32x8::from(<[f32; 8]>::try_from(&acc[i..i + 8]).unwrap());
        let b = f32x8::from(<[f32; 8]>::try_from(&src[i..i + 8]).unwrap());
        acc[i..i + 8].copy_from_slice(&(a + b).to_array());
        i += 8;
    }
    for j in i..len {
        acc[j] += src[j];
    }
}

/// SIMD elementwise scalar divide: `v[..] /= n`, scalar remainder tail.
#[cfg(feature = "simd")]
fn simd_div_scalar(v: &mut [f32], n: f32) {
    let nv = f32x8::splat(n);
    let len = v.len();
    let mut i = 0;
    while i + 8 <= len {
        let a = f32x8::from(<[f32; 8]>::try_from(&v[i..i + 8]).unwrap());
        let result = (a / nv).to_array();
        v[i..i + 8].copy_from_slice(&result);
        i += 8;
    }
    for j in v.iter_mut().take(len).skip(i) {
        *j /= n;
    }
}

/// Elementwise accumulate: `acc[..] += src[..]`, SIMD when the feature is on.
fn add_into(acc: &mut [f32], src: &[f32]) {
    #[cfg(feature = "simd")]
    simd_add_into(acc, src);
    #[cfg(not(feature = "simd"))]
    for (a, s) in acc.iter_mut().zip(src) {
        *a += s;
    }
}

/// Elementwise scalar divide: `v[..] /= n`, SIMD when the feature is on.
fn div_scalar(v: &mut [f32], n: f32) {
    #[cfg(feature = "simd")]
    simd_div_scalar(v, n);
    #[cfg(not(feature = "simd"))]
    for x in v.iter_mut() {
        *x /= n;
    }
}

/// Mean-pools the rows of `table` (a flat `[vocab, dim]` buffer) selected by `ids`,
/// optionally L2-normalizing the result.
///
/// This function only reads from `table`, so it is safe to call from many threads.
/// An empty `ids` gives a zero vector.
fn pool_tokens(
    table: &[f32],
    dim: usize,
    vocab: usize,
    ids: &[u32],
    normalize: bool,
) -> Result<Vec<f32>, EmbedError> {
    let mut pooled = vec![0f32; dim];
    if ids.is_empty() {
        return Ok(pooled);
    }
    for &tok in ids {
        let t = tok as usize;
        if t >= vocab {
            return Err(EmbedError {
                cause: format!("Token id {tok} is out of range for a vocabulary of {vocab} tokens"),
            });
        }
        add_into(&mut pooled, &table[t * dim..(t + 1) * dim]);
    }
    div_scalar(&mut pooled, ids.len() as f32);

    if normalize {
        let norm = pooled.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        for x in &mut pooled {
            *x /= norm;
        }
    }
    Ok(pooled)
}

/// Pools every sequence of the batch, one after the other.
#[cfg(not(feature = "rayon"))]
fn pool_batch(
    table: &[f32],
    dim: usize,
    vocab: usize,
    batch: &[Vec<u32>],
    normalize: bool,
) -> Result<Vec<Vec<f32>>, EmbedError> {
    batch
        .iter()
        .map(|ids| pool_tokens(table, dim, vocab, ids, normalize))
        .collect()
}

/// Pools the sequences of the batch in parallel with `rayon`.
#[cfg(feature = "rayon")]
fn pool_batch(
    table: &[f32],
    dim: usize,
    vocab: usize,
    batch: &[Vec<u32>],
    normalize: bool,
) -> Result<Vec<Vec<f32>>, EmbedError> {
    use rayon::prelude::*;

    batch
        .par_iter()
        .map(|ids| pool_tokens(table, dim, vocab, ids, normalize))
        .collect()
}

/// A static embedding model loaded from disk.
///
/// `StaticEmbedding` lazily loads the underlying tensor and tokenizer on first
/// use, then caches them for subsequent calls. It supports mean-pooled
/// embeddings with optional L2 normalization.
///
/// The embedding matrix is kept as a flat `f32` table. Models smaller than the eager
/// loading threshold are decoded entirely at load time; larger ones are decoded
/// row by row, the first time each token is seen.
#[derive(Clone)]
pub struct StaticEmbedding {
    /// Filesystem path to the model directory.
    pub base_path: PathBuf,
    /// Metadata about the loaded tensor (shape, dtype, offsets).
    pub tensor_details: Option<TensorDetails>,
    /// Whether to L2-normalize output embeddings.
    pub normalize: bool,
    /// Fallback truncation length for the tokenizer
    /// if none is found within the settings.
    /// Defaults to 512 if left to None.
    pub fallback_truncation_length: Option<usize>,
    /// Size of model vocabulary x embedding dimensions
    /// x 4 bytes at which eagerly decoding the model
    /// into a tokens cache is no longer ideal.
    /// Defaults to 256 MB.
    pub eager_loading_threshold: Option<u64>,
    /// Memory-mapped tensor bytes. Dropped (and unmapped) once the model is eagerly decoded.
    tensor: Option<TensorBytes>,
    tokenizer: Option<Arc<Tokenizer>>,
    /// Flat `[vocab, dim]` table of decoded token vectors.
    tokens: Vec<f32>,
    /// One flag per token: whether its row in `tokens` is decoded (lazy loading only).
    decoded: Vec<bool>,
    /// Whether `tokens` was fully decoded at load time.
    eagerly_loaded: bool,
}

impl StaticEmbedding {
    /// Creates a `StaticEmbedding` from a local directory.
    ///
    /// The directory must contain `model.safetensors` and `tokenizer.json`.
    ///
    /// # Arguments
    /// * `path` - Path to the model directory.
    /// * `normalize` - If `Some(true)`, output embeddings will be L2-normalized.
    /// * `fallback_truncation_length` - If the tokenizer does not have a default truncation length set
    ///   use this as truncation length. If left to None, defaults to 512.
    /// * `eager_loading_threshold` - Size in bytes (vocabulary x dimensions x 4) of the decoded
    ///   model below which it is fully decoded at load time. Larger models are decoded on demand.
    ///   If left to None, defaults to 256 MB.
    pub fn from_dir<T: AsRef<Path>>(
        path: T,
        normalize: Option<bool>,
        fallback_truncation_length: Option<usize>,
        eager_loading_threshold: Option<u64>,
    ) -> Result<Self, InvalidModelOrPathError> {
        let p: &Path = path.as_ref();
        if !p.join("model.safetensors").exists() {
            return Err(InvalidModelOrPathError {
                model_or_path: p.to_string_lossy().to_string(),
                details: "Could not find `models.safetensors` in the specified directory"
                    .to_string(),
            });
        }

        if !p.join("tokenizer.json").exists() {
            return Err(InvalidModelOrPathError {
                model_or_path: p.to_string_lossy().to_string(),
                details: "Could not find `tokenizer.json` in the specified directory".to_string(),
            });
        }

        Ok(Self {
            base_path: p.to_owned(),
            normalize: normalize.unwrap_or_default(),
            tokenizer: None,
            tensor: None,
            tensor_details: None,
            tokens: Vec::new(),
            decoded: Vec::new(),
            fallback_truncation_length,
            eager_loading_threshold,
            eagerly_loaded: false,
        })
    }

    /// Downloads a model from the Hugging Face Hub and returns a `StaticEmbedding`.
    ///
    /// # Arguments
    /// * `model_id` - Hugging Face model identifier in `owner/repo_name` format.
    /// * `normalize` - If `Some(true)`, output embeddings will be L2-normalized.
    /// * `force_download` - If `true`, re-downloads files even if they already exist locally.
    /// * `fallback_truncation_length` - If the tokenizer does not have a default truncation length set
    ///   use this as truncation length. If left to None, defaults to 512.
    /// * `eager_loading_threshold` - Size in bytes (vocabulary x dimensions x 4) of the decoded
    ///   model below which it is fully decoded at load time. Larger models are decoded on demand.
    ///   If left to None, defaults to 256 MB.
    #[cfg(feature = "hf-hub")]
    pub async fn from_hf_hub(
        model_id: &str,
        normalize: Option<bool>,
        force_download: bool,
        fallback_truncation_length: Option<usize>,
        eager_loading_threshold: Option<u64>,
    ) -> Result<Self, InvalidModelOrPathError> {
        let client = HFClient::new().map_err(|e| InvalidModelOrPathError {
            model_or_path: model_id.to_string(),
            details: format!("Could not load HF client. Error: {}", e),
        })?;
        let split = model_id.split_once("/");
        if let Some((owner, name)) = split {
            let repo = client.repository(RepoTypeModel, owner, name);
            let base_path = hf_cache_dir().join(model_id.replace("/", "--"));
            for f in DOWNLOAD_FILES {
                // skip downloading if already there, unless we want to forcibly re-download
                if base_path.join(f).exists() && !force_download {
                    continue;
                }
                repo.download_file()
                    .filename(f.to_string())
                    .local_dir(&base_path)
                    .send()
                    .await
                    .map_err(|e| InvalidModelOrPathError {
                        model_or_path: model_id.to_string(),
                        details: format!("Could not download file {}. Error: {}", f, e),
                    })?;
            }
            return Ok(Self {
                base_path,
                normalize: normalize.unwrap_or_default(),
                tokenizer: None,
                tensor: None,
                tensor_details: None,
                tokens: Vec::new(),
                decoded: Vec::new(),
                fallback_truncation_length,
                eager_loading_threshold,
                eagerly_loaded: false,
            });
        }

        Err(InvalidModelOrPathError {
            model_or_path: model_id.to_string(),
            details: "Model ID should be reported as owner/repo_name".to_string(),
        })
    }

    /// Memory-maps the `model.safetensors` file and reads its header.
    ///
    /// The tensor bytes are not copied: the operating system reads them from disk when they
    /// are first used (for example by `eager_load_tokens`).
    ///
    /// This is called lazily by the embedding methods and by `init`. It is public so that
    /// each loading step can be run (and measured) on its own.
    pub fn load_tensor(&mut self) -> Result<(), LoadError> {
        let (details, tensor) = load_safetensors_file(self.base_path.join("model.safetensors"))?;
        self.tensor = Some(tensor);
        self.tensor_details = Some(details);
        Ok(())
    }

    /// Loads the tokenizer from `tokenizer.json`.
    ///
    /// This is called lazily by the embedding methods and by `init`. It is public so that
    /// each loading step can be run (and measured) on its own.
    pub fn load_tokenizer(&mut self) -> Result<(), TokenizationError> {
        let tokenizer = Tokenizer::from_file(
            self.base_path.join("tokenizer.json"),
            self.fallback_truncation_length,
        )?;
        self.tokenizer = Some(Arc::new(tokenizer));
        Ok(())
    }

    /// Builds the `tokens` table from the loaded tensor.
    ///
    /// Below the eager loading threshold, every row is decoded to `f32` right away and
    /// the raw bytes are dropped. Above it, the table is allocated with zeros and rows
    /// are decoded on demand (see `decode_missing`), tracked by `decoded`.
    ///
    /// The tensor must be loaded first (see `load_tensor`), otherwise this does nothing.
    /// It is public so that each loading step can be run (and measured) on its own.
    pub fn eager_load_tokens(&mut self) -> Result<(), EmbedError> {
        let eager_loading_threshold = self
            .eager_loading_threshold
            .unwrap_or(DEFAULT_EAGER_LOADING_THRESHOLD);
        let (Some(tensor), Some(details)) = (self.tensor.as_ref(), self.tensor_details) else {
            return Ok(());
        };
        let (vocab, dim) = (details.shape[0] as usize, details.shape[1] as usize);
        let row_bytes = dim * size_of::<f32>();
        let expected_bytes = vocab * row_bytes;
        if tensor.len() != expected_bytes {
            return Err(EmbedError {
                cause: format!(
                    "Tensor size mismatch: shape {:?} expects {} bytes, found {}",
                    details.shape,
                    expected_bytes,
                    tensor.len()
                ),
            });
        }
        if details.shape[0] * details.shape[1] * 4 < eager_loading_threshold {
            let mut new_tokens: Vec<f32> = Vec::with_capacity(vocab * dim);
            for chunk in tensor.chunks_exact(row_bytes) {
                decode_row_into(chunk, &mut new_tokens);
            }
            self.tokens = new_tokens;
            self.eagerly_loaded = true;
            self.tensor = None;
        } else {
            // untouched zero pages do not use physical memory
            self.tokens = vec![0f32; vocab * dim];
            self.decoded = vec![false; vocab];
        }
        Ok(())
    }

    /// Decodes, once, the rows of every token in `batch` that is not in `tokens` yet.
    ///
    /// Only used when the model was not eagerly loaded. Token IDs that are out of range
    /// are skipped here and reported by `pool_tokens`.
    fn decode_missing(&mut self, batch: &[Vec<u32>]) -> Result<(), EmbedError> {
        let (Some(tensor), Some(details)) = (self.tensor.as_deref(), self.tensor_details) else {
            return Err(EmbedError {
                cause: "Tensor should be non-null at this point".to_string(),
            });
        };
        let (vocab, dim) = (details.shape[0] as usize, details.shape[1] as usize);
        let row_bytes = dim * size_of::<f32>();
        for &tok in batch.iter().flatten() {
            let t = tok as usize;
            if t >= vocab || self.decoded[t] {
                continue;
            }
            let row = &tensor[t * row_bytes..(t + 1) * row_bytes];
            for (value, c) in self.tokens[t * dim..(t + 1) * dim]
                .iter_mut()
                .zip(row.as_chunks::<4>().0)
            {
                *value = f32::from_le_bytes(*c);
            }
            self.decoded[t] = true;
        }
        Ok(())
    }

    /// Pre-load the model and the tokenizer, and decode the model if it is
    /// smaller than the eager loading threshold.
    /// They will be lazy-loaded on first request otherwise.
    ///
    /// The tensor and the tokenizer are loaded at the same time, on two threads.
    pub fn init(&mut self) -> Result<(), EmbedError> {
        let tok_path = self.base_path.join("tokenizer.json");
        let (tkr, tnsr) = std::thread::scope(|s| {
            let tensor_handle =
                s.spawn(|| load_safetensors_file(self.base_path.join("model.safetensors")));
            let tok_res = Tokenizer::from_file(tok_path, self.fallback_truncation_length);

            (tok_res, tensor_handle.join())
        });
        let tokenizer = tkr?;
        let res = tnsr.map_err(|_| EmbedError {
            cause: "The tensor thread panicked".to_string(),
        })?;
        let (dets, bts) = res?;
        self.tensor_details = Some(dets);
        self.tensor = Some(bts);
        self.tokenizer = Some(Arc::new(tokenizer));

        self.eager_load_tokens()
    }

    /// Generates an embedding for a pre-tokenized sequence of token IDs.
    ///
    /// The tensor is loaded lazily on first call if it has not already
    /// been initialized with a call to `init`. Embeddings are mean-pooled
    /// and optionally normalized. An empty sequence gives a zero vector, and
    /// a token ID outside the vocabulary gives an error. The IDs are used as given:
    /// the unknown token is only removed from texts that are tokenized by this crate.
    pub fn embed_tokens(&mut self, tokens: Vec<u32>) -> Result<Vec<f32>, EmbedError> {
        self.embed_token_batch(&[tokens])?
            .pop()
            .ok_or_else(|| EmbedError {
                cause: "Embedding batch should not be empty at this point".to_string(),
            })
    }

    /// Generates one embedding for each pre-tokenized sequence in `batch`.
    ///
    /// With the `rayon` feature, the sequences are pooled in parallel.
    /// Without it, they are pooled one after the other.
    pub fn embed_token_batch(&mut self, batch: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, EmbedError> {
        // an empty table means that neither the eager nor the lazy table was built yet
        if self.tokens.is_empty() {
            if self.tensor.is_none() {
                self.load_tensor()?;
            }
            self.eager_load_tokens()?;
        }
        let Some(details) = self.tensor_details else {
            return Err(EmbedError {
                cause: "Tensor details should be non-null at this point".to_string(),
            });
        };
        if !self.eagerly_loaded {
            self.decode_missing(batch)?;
        }
        pool_batch(
            &self.tokens,
            details.shape[1] as usize,
            details.shape[0] as usize,
            batch,
            self.normalize,
        )
    }

    /// The tokenizer, loaded on first use.
    fn tokenizer(&mut self) -> Result<Arc<Tokenizer>, EmbedError> {
        if self.tokenizer.is_none() {
            self.load_tokenizer().map_err(|e| EmbedError {
                cause: format!("Could not load tokenizer: {e}"),
            })?;
        }
        self.tokenizer.clone().ok_or_else(|| EmbedError {
            cause: "Tokenizer should be non-null at this point".to_string(),
        })
    }

    /// The token ids of each text, as `embed_texts` pools them: truncated, and without
    /// the unknown token of a WordPiece tokenizer.
    ///
    /// The tokenizer is loaded lazily on first call.
    pub fn tokenize(&mut self, texts: &[&str]) -> Result<Vec<Vec<u32>>, EmbedError> {
        Ok(self.tokenizer()?.encode_batch(texts))
    }

    /// Tokenizes `texts` in batches of `batch_size` and returns one embedding
    /// for each text, in the same order as the input.
    ///
    /// The tokenizer and tensor are loaded lazily on first call. Inputs are
    /// truncated but not padded: the mean-pooling reads real tokens only. The unknown
    /// token of a WordPiece tokenizer is removed from each text before pooling.
    ///
    /// With the `rayon` feature, the texts of a batch are tokenized in parallel.
    pub fn embed_texts(
        &mut self,
        texts: &[&str],
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<f32>>, EmbedError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let tokenizer = self.tokenizer()?;
        let batch_size = batch_size.unwrap_or(DEFAULT_BATCH_SIZE).max(1);
        let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        for batch in texts.chunks(batch_size) {
            let ids = tokenizer.encode_batch(batch);
            embeddings.extend(self.embed_token_batch(&ids)?);
        }
        Ok(embeddings)
    }

    /// Tokenizes `text` and returns its embedding.
    ///
    /// This is `embed_texts` for a single text.
    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let mut result = self.embed_texts(&[text], Some(1))?;
        Ok(result.pop().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_from_directory() {
        let _ = StaticEmbedding::from_dir("testfiles/", None, None, None)
            .expect("Should be able to load model from testfiles");
    }

    #[test]
    fn test_load_tensor() {
        let mut model = StaticEmbedding::from_dir("testfiles/", None, None, None)
            .expect("Should be able to load model from testfiles");
        model.load_tensor().expect("Should be able to load tensor");
        assert!(model.tensor.is_some());
    }

    #[test]
    fn test_load_tokenizer() {
        let mut model = StaticEmbedding::from_dir("testfiles/", None, None, None)
            .expect("Should be able to load model from testfiles");
        model
            .load_tokenizer()
            .expect("Should be able to load tokenizer");
        assert!(model.tokenizer.is_some());
    }

    #[test]
    fn test_decode_row_appends_values() {
        let bytes = [3.5f32, -1.25f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let mut values = vec![1.0];
        decode_row_into(&bytes, &mut values);
        assert_eq!(values, vec![1.0, 3.5, -1.25]);
    }

    #[test]
    fn test_eager_loading_builds_full_table() {
        let mut model = StaticEmbedding::from_dir("testfiles/", None, None, None)
            .expect("Should be able to load model from testfiles");
        let _ = model
            .embed_text("hello there!")
            .expect("Should be able to embed text");
        let details = model.tensor_details.expect("Tensor details should be set");
        assert!(model.eagerly_loaded);
        assert!(model.tensor.is_none());
        assert_eq!(
            model.tokens.len() as u64,
            details.shape[0] * details.shape[1]
        );
    }

    #[test]
    fn test_lazy_loading_decodes_only_used_tokens() {
        // a threshold of 0 bytes forces lazy loading
        let mut model = StaticEmbedding::from_dir("testfiles/", None, None, Some(0))
            .expect("Should be able to load model from testfiles");
        let _ = model
            .embed_text("hello there!")
            .expect("Should be able to embed text");
        assert!(!model.eagerly_loaded);
        assert!(model.tensor.is_some());
        let n_decoded = model.decoded.iter().filter(|d| **d).count();
        assert!(n_decoded > 0);
        assert!(n_decoded < model.decoded.len());
        // token for 'hello'
        assert!(model.decoded[6598]);
    }

    #[test]
    fn test_lazy_and_eager_loading_give_same_embeddings() {
        let texts = ["hello there!", "this is a longer sentence to embed", "hi"];
        let mut eager = StaticEmbedding::from_dir("testfiles/", Some(true), None, None)
            .expect("Should be able to load model from testfiles");
        let mut lazy = StaticEmbedding::from_dir("testfiles/", Some(true), None, Some(0))
            .expect("Should be able to load model from testfiles");
        assert_eq!(
            eager.embed_texts(&texts, None).expect("Should embed"),
            lazy.embed_texts(&texts, None).expect("Should embed")
        );
    }

    #[test]
    fn test_embed_texts_matches_embed_text_in_order() {
        let texts = ["hello there!", "this is a longer sentence to embed", "hi"];
        let mut model = StaticEmbedding::from_dir("testfiles/", None, None, None)
            .expect("Should be able to load model from testfiles");
        // a batch size smaller than the input forces several batches
        let batched = model
            .embed_texts(&texts, Some(2))
            .expect("Should embed the batch");
        assert_eq!(batched.len(), texts.len());
        for (text, embedding) in texts.iter().zip(&batched) {
            assert_eq!(
                &model.embed_text(text).expect("Should embed text"),
                embedding
            );
        }
    }
}
