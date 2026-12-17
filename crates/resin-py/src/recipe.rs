//! Python protocol adapters; model-format state lives in resin-recipe.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use crate::media_preprocess::MediaCache;
use crate::recipe_events::{self, ParserEvent};
use crate::recipe_types::{MediaSources, Message, RenderOptions, Role, Tool};
use numpy::PyArray1;
use pyo3::{
    exceptions::{PyAttributeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyTuple},
};
use pythonize::{depythonize, pythonize};
use resin_http::RawPrompt;
use resin_recipe::{
    AttributedEvent, AttributedText, Decoder, Encoder, Error, FinishReason, PlainParser,
    ResponseParser, Tokenizer, TokenizerDecoder, TokenizerEncoder, ToolScope,
};
use serde_json::{Value, json};

#[derive(Clone)]
enum TokenizerSource {
    Native(Arc<Tokenizer>, Arc<TokenizerEncoder>),
    Python {
        object: Arc<Py<PyAny>>,
        decode: Arc<Py<PyAny>>,
    },
}

/// A tokenizer shared by rendering, response parsing, and token metadata.
///
/// Fast Hugging Face tokenizers are snapshotted into Rust. Custom Python
/// tokenizers remain supported through their decode method.
#[pyclass(frozen, skip_from_py_object, module = "resin._resin")]
#[derive(Clone)]
pub(crate) struct RecipeTokenizer {
    source: TokenizerSource,
    name_or_path: Option<String>,
}

#[pymethods]
impl RecipeTokenizer {
    #[new]
    pub(crate) fn new(tokenizer: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(prepared) = tokenizer.cast::<Self>() {
            return Ok(prepared.borrow().clone());
        }
        let name_or_path = optional_attr(tokenizer, "name_or_path")?
            .and_then(|value| value.extract::<String>().ok());
        let backend =
            optional_attr(tokenizer, "backend_tokenizer")?.unwrap_or_else(|| tokenizer.clone());
        let serialize = optional_attr(&backend, "to_str")?.filter(|method| method.is_callable());
        let source = if let Some(serialize) = serialize {
            let json: String = serialize.call0()?.extract()?;
            let native = Tokenizer::from_bytes(json.as_bytes())
                .map_err(|error| PyValueError::new_err(format!("invalid tokenizer: {error}")))?;
            {
                let tokenizer = Arc::new(native);
                let encoder =
                    Arc::new(TokenizerEncoder::new(tokenizer.clone()).map_err(recipe_error)?);
                TokenizerSource::Native(tokenizer, encoder)
            }
        } else {
            let decode = tokenizer.getattr("decode")?;
            if !decode.is_callable() {
                return Err(PyValueError::new_err("tokenizer.decode must be callable"));
            }
            TokenizerSource::Python {
                object: Arc::new(tokenizer.clone().unbind()),
                decode: Arc::new(decode.unbind()),
            }
        };
        Ok(Self {
            source,
            name_or_path,
        })
    }

    #[getter]
    fn is_native(&self) -> bool {
        matches!(self.source, TokenizerSource::Native(..))
    }

    #[getter]
    fn name_or_path(&self) -> Option<&str> {
        self.name_or_path.as_deref()
    }

    #[pyo3(signature = (text, *, add_special_tokens = false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => tokenizer
                .encode(text, add_special_tokens)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| PyValueError::new_err(error.to_string())),
            TokenizerSource::Python { object, .. } => Python::attach(|py| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("add_special_tokens", add_special_tokens)?;
                object
                    .bind(py)
                    .call_method("encode", (text,), Some(&kwargs))?
                    .extract()
            }),
        }
    }

    #[pyo3(signature = (token_ids: "Sequence[int] | npt.NDArray[np.uint32]", *, skip_special_tokens = false))]
    fn decode(&self, token_ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => tokenizer
                .decode(&token_ids, skip_special_tokens)
                .map_err(|error| PyValueError::new_err(error.to_string())),
            TokenizerSource::Python { decode, .. } => Python::attach(|py| {
                let kwargs = PyDict::new(py);
                kwargs.set_item("skip_special_tokens", skip_special_tokens)?;
                decode.bind(py).call((token_ids,), Some(&kwargs))?.extract()
            }),
        }
    }

    fn token_to_id(&self, token: &str) -> PyResult<Option<u32>> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => Ok(tokenizer.token_to_id(token)),
            TokenizerSource::Python { object, .. } => Python::attach(|py| {
                let tokenizer = object.bind(py);
                let method = match optional_attr(tokenizer, "convert_tokens_to_ids")? {
                    Some(method) => method,
                    None => tokenizer.getattr("token_to_id")?,
                };
                method.call1((token,))?.extract()
            }),
        }
    }

    fn id_to_token(&self, token_id: u32) -> PyResult<Option<String>> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => Ok(tokenizer.id_to_token(token_id)),
            TokenizerSource::Python { object, .. } => Python::attach(|py| {
                let tokenizer = object.bind(py);
                let method = match optional_attr(tokenizer, "convert_ids_to_tokens")? {
                    Some(method) => method,
                    None => tokenizer.getattr("id_to_token")?,
                };
                method.call1((token_id,))?.extract()
            }),
        }
    }

    /// Serialize the prepared native snapshot, for external tokenizer tools.
    fn to_str(&self) -> PyResult<String> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => tokenizer
                .to_string(false)
                .map_err(|error| PyValueError::new_err(error.to_string())),
            TokenizerSource::Python { .. } => Err(PyValueError::new_err(
                "custom Python tokenizer has no serialized backend",
            )),
        }
    }
}

pub(crate) fn optional_attr<'py>(
    object: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match object.getattr(name) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.is_instance_of::<PyAttributeError>(object.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

impl RecipeTokenizer {
    pub(crate) fn native(&self) -> Option<Arc<Tokenizer>> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => Some(tokenizer.clone()),
            TokenizerSource::Python { .. } => None,
        }
    }

    /// Added special-token IDs from the native snapshot. Empty when the
    /// tokenizer has no snapshot, because those IDs are not available.
    fn special_token_ids(&self) -> Vec<u32> {
        let Some(tokenizer) = self.native() else {
            return Vec::new();
        };
        tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect()
    }

    fn decoder(&self) -> Result<Box<dyn Decoder>, Error> {
        match &self.source {
            TokenizerSource::Native(tokenizer, _) => {
                Ok(Box::new(TokenizerDecoder::new(tokenizer.clone())?))
            }
            TokenizerSource::Python { decode, .. } => Ok(Box::new(PythonDecoder {
                decode: decode.clone(),
                ids: Vec::new(),
                emitted: String::new(),
            })),
        }
    }
}

/// Compatibility adapter for custom tokenizers without a serialized backend.
/// These retain cumulative decoding; production fast tokenizers use Rust's
/// streaming decoder instead.
struct PythonDecoder {
    decode: Arc<Py<PyAny>>,
    ids: Vec<u32>,
    emitted: String,
}

impl PythonDecoder {
    fn decoded(&self) -> Result<String, Error> {
        Python::attach(|py| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("skip_special_tokens", false)?;
            self.decode
                .bind(py)
                .call((&self.ids,), Some(&kwargs))?
                .extract()
        })
        .map_err(|error: PyErr| Error::new(error.to_string()))
    }

    fn delta(&mut self, text: &str) -> Result<String, Error> {
        let delta = text
            .strip_prefix(&self.emitted)
            .ok_or_else(|| Error::new("decoded output is not prefix-stable"))?
            .to_owned();
        self.emitted = text.to_owned();
        Ok(delta)
    }
}

impl Decoder for PythonDecoder {
    fn push(&mut self, ids: &[u32], _token_start: u32) -> Result<AttributedText, Error> {
        self.ids.extend_from_slice(ids);
        let text = self.decoded()?;
        self.delta(text.trim_end_matches('\u{fffd}'))
            .map(AttributedText::plain)
    }

    fn finish(&mut self) -> Result<AttributedText, Error> {
        if self.ids.is_empty() {
            return Ok(AttributedText::default());
        }
        let text = self.decoded()?;
        let delta = self.delta(&text)?;
        self.reset();
        Ok(AttributedText::plain(delta))
    }

    fn reset(&mut self) {
        self.ids.clear();
        self.emitted.clear();
    }
}

pub(crate) type SharedParser = Arc<Mutex<Box<dyn ResponseParser>>>;

pub(crate) fn feed(parser: &SharedParser, ids: &[u32]) -> PyResult<Vec<AttributedEvent>> {
    parser
        .lock()
        .map_err(|_| PyValueError::new_err("response parser lock is poisoned"))?
        .feed(ids)
        .map_err(recipe_error)
}

pub(crate) fn finish(
    parser: &SharedParser,
    reason: FinishReason,
) -> PyResult<Vec<AttributedEvent>> {
    parser
        .lock()
        .map_err(|_| PyValueError::new_err("response parser lock is poisoned"))?
        .finish(reason)
        .map_err(recipe_error)
}

fn parse_finish_reason(reason: &str) -> PyResult<FinishReason> {
    match reason {
        "stop" => Ok(FinishReason::Stop),
        "length" => Ok(FinishReason::Length),
        _ => Err(PyValueError::new_err(
            "finish reason must be 'stop' or 'length'",
        )),
    }
}

fn recipe_error(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

impl RecipeTokenizer {
    fn encoder(&self) -> Arc<dyn Encoder> {
        match &self.source {
            TokenizerSource::Native(_, encoder) => encoder.clone(),
            TokenizerSource::Python { object, .. } => Arc::new(PythonEncoder(object.clone())),
        }
    }
}
struct PythonEncoder(Arc<Py<PyAny>>);
impl PythonEncoder {
    fn raw(tokenizer: &Bound<'_, PyAny>, text: &str) -> PyResult<Vec<u32>> {
        let kwargs = PyDict::new(tokenizer.py());
        kwargs.set_item("add_special_tokens", false)?;
        tokenizer
            .call_method("encode", (text,), Some(&kwargs))?
            .extract()
    }
}
impl Encoder for PythonEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        Python::attach(|py| {
            let tokenizer = self.0.bind(py);
            if let Some(ordinary) = optional_attr(tokenizer, "encode_ordinary")? {
                ordinary.call1((text,))?.extract()
            } else {
                Self::raw(tokenizer, text)
            }
        })
        .map_err(|error: PyErr| Error::new(error.to_string()))
    }
    fn special_id(&self, spelling: &str) -> Result<u32, Error> {
        Python::attach(|py| {
            let tokenizer = self.0.bind(py);
            let value = if let Some(method) = optional_attr(tokenizer, "convert_tokens_to_ids")? {
                method.call1((spelling,))?
            } else {
                tokenizer.call_method1("token_to_id", (spelling,))?
            };
            if value.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err("control token IDs must be integers"));
            }
            let id: u32 = value.extract()?;
            let inverse = match optional_attr(tokenizer, "convert_ids_to_tokens")? {
                Some(inverse) => Some(inverse),
                None => optional_attr(tokenizer, "id_to_token")?,
            };
            if let Some(inverse) = inverse {
                let round_trip: String = inverse.call1((id,))?.extract()?;
                if round_trip != spelling {
                    return Err(PyValueError::new_err("control token did not round-trip"));
                }
            }
            Ok(id)
        })
        .map_err(|error: PyErr| {
            Error::new(format!("missing model control token {spelling:?}: {error}"))
        })
    }
}

/// Common native handle recognized directly by the HTTP actor.
#[pyclass(name = "_NativeResponseParser", frozen, module = "resin._resin")]
pub(crate) struct NativeResponseParser {
    pub(crate) inner: SharedParser,
}
#[pymethods]
impl NativeResponseParser {
    #[pyo3(signature = (token_ids: "Sequence[int] | npt.NDArray[np.uint32]"))]
    fn feed(&self, py: Python<'_>, token_ids: Vec<u32>) -> PyResult<Vec<Py<ParserEvent>>> {
        let events = py.detach(|| feed(&self.inner, &token_ids))?;
        recipe_events::to_python(py, events)
    }

    #[pyo3(signature = (reason: r#"Literal["stop", "length"]"#))]
    fn finish(&self, py: Python<'_>, reason: &str) -> PyResult<Vec<Py<ParserEvent>>> {
        let reason = parse_finish_reason(reason)?;
        let events = py.detach(|| finish(&self.inner, reason))?;
        recipe_events::to_python(py, events)
    }
}

/// Rendered IDs and optional prepared media. Native parser state contains no pixels.
#[pyclass(frozen, module = "resin._resin")]
pub(crate) struct RenderedPrompt {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) media: Option<Py<PyTuple>>,
    seed: Option<ParserSeed>,
}
struct ParserSeed {
    recipe_id: u64,
    request: Value,
    /// Raw prompts bypass the recipe's response grammar.
    plain: bool,
}
#[pymethods]
impl RenderedPrompt {
    #[new]
    #[pyo3(signature=(token_ids: "Sequence[int] | npt.NDArray[np.uint32]", *, media: "tuple[Media, ...] | None" = None))]
    fn new(token_ids: Vec<u32>, media: Option<Py<PyTuple>>) -> Self {
        Self {
            token_ids,
            media,
            seed: None,
        }
    }
    #[getter]
    fn token_ids<'py>(this: Bound<'py, Self>) -> Bound<'py, PyArray1<u32>> {
        crate::arrays::readonly_view(this.clone().into_any(), &this.get().token_ids)
    }
    #[getter]
    fn media(&self, py: Python<'_>) -> Option<Py<PyTuple>> {
        self.media.as_ref().map(|m| m.clone_ref(py))
    }
}

/// A native model recipe constructed by get_native_recipe.
#[pyclass(frozen, module = "resin._resin", skip_from_py_object)]
pub(crate) struct NativeRecipe {
    tokenizer: RecipeTokenizer,
    encoder: Arc<dyn Encoder>,
    recipe: Box<dyn resin_recipe::Recipe>,
    id: u64,
    stop_token_ids: OnceLock<Vec<u32>>,
    media_cache: MediaCache,
}
impl NativeRecipe {
    pub(crate) fn resolved_stop_token_ids(&self) -> PyResult<&[u32]> {
        if let Some(ids) = self.stop_token_ids.get() {
            return Ok(ids);
        }
        let ids = self
            .recipe
            .stop_token_ids(self.encoder.as_ref())
            .map_err(recipe_error)?;
        // Resolve lazily so template inspection does not require a complete
        // tokenizer. Once published, the backing vector never changes.
        let _ = self.stop_token_ids.set(ids);
        Ok(self.stop_token_ids.get().unwrap())
    }
    pub(crate) fn message_from_wire(&self, py: Python<'_>, value: &Value) -> PyResult<Message> {
        let mut message = Message::from_wire(py, value)?;
        message.lower_wire_fields(&self.recipe.message_policy());
        Ok(message)
    }
    fn request(
        &self,
        py: Python<'_>,
        messages: &[Py<Message>],
        tools: &[Py<Tool>],
        options: Option<&RenderOptions>,
    ) -> PyResult<(Value, MediaSources)> {
        let mut values = Vec::new();
        let mut sources = Vec::new();
        let mut definitions = tools
            .iter()
            .map(|t| t.borrow(py).declaration())
            .collect::<Vec<_>>();
        for (index, message) in messages.iter().enumerate() {
            let message = message.borrow(py);
            message.validate_for(&self.recipe.message_policy())?;
            let mut rendered = message.render_values(py, &mut sources)?;
            if !message.tools.is_empty() {
                if !matches!(message.role, Role::SYSTEM | Role::DEVELOPER) {
                    return Err(PyValueError::new_err(
                        "tool declarations belong to instruction messages",
                    ));
                }
                if matches!(
                    self.recipe.message_policy().tools,
                    ToolScope::InitialInstruction
                ) {
                    if index != 0 {
                        return Err(PyValueError::new_err(
                            "this recipe supports tool declarations only in the initial instruction message",
                        ));
                    }
                    if !definitions.is_empty() {
                        return Err(PyValueError::new_err(
                            "pass tools either on the initial message or to render, not both",
                        ));
                    }
                    definitions = message.tools.iter().map(Tool::declaration).collect();
                    for item in &mut rendered {
                        item.as_object_mut().unwrap().remove("tools");
                    }
                }
            }
            values.extend(rendered);
        }
        let extra = options.map(RenderOptions::to_map).unwrap_or_default();
        Ok((
            json!({"messages":values,"tools":definitions,"extra":extra}),
            sources,
        ))
    }
    fn render_request(
        &self,
        py: Python<'_>,
        request: Value,
        sources: MediaSources,
    ) -> PyResult<RenderedPrompt> {
        let (token_ids, media) = if sources.is_empty() {
            (
                py.detach(|| self.recipe.render(&request)?.encode(self.encoder.as_ref()))
                    .map_err(recipe_error)?,
                None,
            )
        } else {
            let modalities = self.recipe.input_modalities();
            if let Some((kind, _)) = sources.iter().find(|(kind, _)| !modalities.contains(kind)) {
                return Err(PyValueError::new_err(format!(
                    "this recipe does not support media of type {kind}"
                )));
            }
            let prompt = py.detach(|| self.recipe.render(&request).map_err(recipe_error))?;
            let (ids, media) = self.media_cache.render(
                py,
                self.recipe.as_ref(),
                prompt,
                sources,
                self.encoder.as_ref(),
                self.tokenizer.is_native(),
            )?;
            (ids, Some(media))
        };
        // Parser creation needs controls, schemas and IDs, never images or conversation history.
        let seed = ParserSeed {
            recipe_id: self.id,
            request: json!({"tools":request["tools"],"extra":request["extra"]}),
            plain: false,
        };
        Ok(RenderedPrompt {
            token_ids,
            media,
            seed: Some(seed),
        })
    }
    /// Tokenize a raw prompt as given: no chat template, no added special tokens.
    pub(crate) fn render_raw(
        &self,
        py: Python<'_>,
        prompt: &RawPrompt,
    ) -> PyResult<RenderedPrompt> {
        let token_ids = match prompt {
            RawPrompt::Text(text) => py
                .detach(|| self.encoder.encode_text(text))
                .map_err(recipe_error)?,
            RawPrompt::TokenIds(ids) => {
                let unknown = py.detach(|| -> PyResult<Option<u32>> {
                    let Some(tokenizer) = self.tokenizer.native() else {
                        return Err(PyValueError::new_err(
                            "token-id prompts require a native tokenizer snapshot",
                        ));
                    };
                    Ok(ids
                        .iter()
                        .copied()
                        .find(|&id| tokenizer.id_to_token(id).is_none()))
                })?;
                if let Some(id) = unknown {
                    return Err(PyValueError::new_err(format!(
                        "prompt token id {id} is outside the tokenizer vocabulary"
                    )));
                }
                ids.clone()
            }
        };
        if token_ids.is_empty() {
            return Err(PyValueError::new_err("prompt tokenized to no tokens"));
        }
        Ok(RenderedPrompt {
            token_ids,
            media: None,
            seed: Some(ParserSeed {
                recipe_id: self.id,
                request: Value::Null,
                plain: true,
            }),
        })
    }
}
#[pymethods]
impl NativeRecipe {
    fn _media_preparation_cache_info(&self) -> HashMap<&'static str, usize> {
        self.media_cache.info().into_iter().collect()
    }

    #[getter]
    fn tokenizer(&self) -> RecipeTokenizer {
        self.tokenizer.clone()
    }

    #[getter]
    fn input_modalities(&self) -> Vec<&'static str> {
        self.recipe.input_modalities().to_vec()
    }
    #[pyo3(signature=(messages: "Sequence[Message]", *, tools: "Sequence[Tool]" = Vec::new(), options=None))]
    pub(crate) fn render(
        &self,
        py: Python<'_>,
        messages: Vec<Py<Message>>,
        tools: Vec<Py<Tool>>,
        options: Option<&RenderOptions>,
    ) -> PyResult<RenderedPrompt> {
        let (request, sources) = self.request(py, &messages, &tools, options)?;
        self.render_request(py, request, sources)
    }
    #[pyo3(signature=(messages: "Sequence[Message]", *, tools: "Sequence[Tool]" = Vec::new(), options=None))]
    /// Inspect the template before tokenization and media expansion.
    fn debug_render_text(
        &self,
        py: Python<'_>,
        messages: Vec<Py<Message>>,
        tools: Vec<Py<Tool>>,
        options: Option<&RenderOptions>,
    ) -> PyResult<String> {
        let (request, _) = self.request(py, &messages, &tools, options)?;
        py.detach(|| {
            self.recipe
                .render(&request)
                .map(|prompt| prompt.rendered_text())
                .map_err(recipe_error)
        })
    }
    /// Static model stop tokens, returned as an owned list.
    #[getter]
    fn stop_token_ids(&self) -> PyResult<Vec<u32>> {
        Ok(self.resolved_stop_token_ids()?.to_vec())
    }
    pub(crate) fn create_parser(
        &self,
        py: Python<'_>,
        prompt: &RenderedPrompt,
    ) -> PyResult<NativeResponseParser> {
        let seed = prompt
            .seed
            .as_ref()
            .filter(|seed| seed.recipe_id == self.id)
            .ok_or_else(|| {
                PyValueError::new_err("prompt must have been rendered by this recipe instance")
            })?;
        let parser = py.detach(|| {
            let decoder = self.tokenizer.decoder().map_err(recipe_error)?;
            if seed.plain {
                let stops = self.resolved_stop_token_ids()?.to_vec();
                let specials = self.tokenizer.special_token_ids();
                return Ok(
                    Box::new(PlainParser::new(decoder, stops, specials)) as Box<dyn ResponseParser>
                );
            }
            self.recipe
                .create_parser(
                    self.encoder.as_ref(),
                    decoder,
                    &seed.request,
                    &prompt.token_ids,
                )
                .map_err(recipe_error)
        })?;
        Ok(NativeResponseParser {
            inner: Arc::new(Mutex::new(parser)),
        })
    }
    #[pyo3(signature=(token_ids: "Sequence[int] | npt.NDArray[np.uint32]", *, prompt))]
    fn parse_response(
        &self,
        py: Python<'_>,
        token_ids: Vec<u32>,
        prompt: &RenderedPrompt,
    ) -> PyResult<Py<PyAny>> {
        let parser = self.create_parser(py, prompt)?;
        let events = py.detach(|| {
            let mut events = feed(&parser.inner, &token_ids)?;
            events.extend(finish(&parser.inner, FinishReason::Stop)?);
            Ok::<_, PyErr>(events)
        })?;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::<Value>::new();
        let mut indices = HashMap::new();
        for event in events {
            match event.event {
                resin_recipe::Event::TextDelta { delta } => content.push_str(&delta),
                resin_recipe::Event::ReasoningDelta { delta } => reasoning.push_str(&delta),
                resin_recipe::Event::ToolCallStart { index, id, name } => {
                    indices.insert(index, calls.len());
                    calls.push(json!({"id":id,"name":name,"arguments":""}));
                }
                resin_recipe::Event::ToolCallArgumentsDelta { index, delta } => {
                    if let Some(index) = indices.get(&index) {
                        let previous = calls[*index]["arguments"].as_str().unwrap_or("");
                        calls[*index]["arguments"] = json!(format!("{previous}{delta}"));
                    }
                }
            }
        }
        Ok(pythonize(
            py,
            &json!({"content":content,"reasoning_content":reasoning,"tool_calls":calls}),
        )?
        .unbind())
    }
}

fn recipe_default(owner: &Bound<'_, PyAny>, key: &str) -> PyResult<Value> {
    if key == "conversation_start_date" {
        let date = owner
            .py()
            .import("datetime")?
            .getattr("date")?
            .call_method0("today")?;
        return Ok(depythonize(&date.call_method0("isoformat")?)?);
    }
    let Some(processor) = optional_attr(owner, key)? else {
        return Ok(json!({}));
    };
    if processor.is_none() || !processor.hasattr("to_dict")? {
        return Ok(json!({}));
    }
    Ok(depythonize(&processor.call_method0("to_dict")?)?)
}

fn native_recipe<R: resin_recipe::Recipe + 'static>(
    owner: &Bound<'_, PyAny>,
    params: Value,
    stop_token_ids: Option<Vec<u32>>,
) -> PyResult<NativeRecipe> {
    let provider_error = std::cell::Cell::new(None);
    let recipe = R::from_config(params, &|key| {
        recipe_default(owner, key).map_err(|error| {
            let message = error.to_string();
            provider_error.set(Some(error));
            Error::new(message)
        })
    })
    .map_err(|error| {
        provider_error
            .into_inner()
            .unwrap_or_else(|| recipe_error(error))
    })?;
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let original_tokenizer = optional_attr(owner, "tokenizer")?.unwrap_or_else(|| owner.clone());
    let tokenizer = RecipeTokenizer::new(&original_tokenizer)?;
    Ok(NativeRecipe {
        encoder: tokenizer.encoder(),
        tokenizer,
        recipe: Box::new(recipe),
        id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        stop_token_ids: stop_token_ids.map(OnceLock::from).unwrap_or_default(),
        media_cache: MediaCache::default(),
    })
}

/// Construct a native recipe from a canonical name and typed family parameters.
#[pyfunction]
#[pyo3(signature = (name, tokenizer, *, stop_token_ids: "Sequence[int] | None" = None, **kwargs))]
pub(crate) fn get_native_recipe(
    name: &str,
    tokenizer: &Bound<'_, PyAny>,
    stop_token_ids: Option<Vec<u32>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<NativeRecipe> {
    use resin_recipe::{deepseek, gemma, glm, gpt_oss, inkling2, lfm2, qwen};
    type Constructor = fn(&Bound<'_, PyAny>, Value, Option<Vec<u32>>) -> PyResult<NativeRecipe>;
    let constructors: &[(&str, Constructor)] = &[
        ("gpt_oss", native_recipe::<gpt_oss::GptOssRecipe>),
        ("deepseek_v41", native_recipe::<deepseek::DeepSeekV41Recipe>),
        ("glm5_3_flash", native_recipe::<glm::Glm53FlashRecipe>),
        ("gemma4", native_recipe::<gemma::Gemma4Recipe>),
        ("inkling2", native_recipe::<inkling2::Inkling2Recipe>),
        ("lfm2", native_recipe::<lfm2::Lfm2Recipe>),
        ("qwen3_5", native_recipe::<qwen::Qwen35Recipe>),
        ("qwen3_8", native_recipe::<qwen::Qwen38Recipe>),
        ("ornith", native_recipe::<qwen::OrnithRecipe>),
    ];
    let (_, construct) = constructors
        .iter()
        .find(|(key, _)| *key == name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown native recipe: {name}")))?;
    let params = kwargs
        .map(|kwargs| depythonize::<Value>(kwargs))
        .transpose()?
        .unwrap_or_else(|| json!({}));
    construct(tokenizer, params, stop_token_ids)
}
