import json
import re
import urllib.error
import urllib.request


DEFAULT_POSITIVE_PREFIX = "score_9, score_8_up, score_7_up, rating_safe"
DEFAULT_NEGATIVE_PREFIX = "score_4, score_5, score_6, bad anatomy, worst quality, low quality"
DEFAULT_API_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_API_KEY = ""
DEFAULT_MODEL = "deepseek-reasoner"
DEFAULT_USER_PROMPT = "A silver-haired girl wearing a winter coat stands on a snowy city street at night, shown in an upper-body shot with warm street lights in the background."
DEFAULT_SYSTEM_PROMPT = """You convert natural-language image requests into Stable Diffusion prompts for anime and illustration models.

Return JSON only, with this exact shape:
{
  "positive": ["tag 1", "tag 2"],
  "negative": ["tag a", "tag b"]
}

Rules:
- Output short English tags only, not prose sentences.
- Prefer booru-style tags and tag fragments that work well in image models.
- Put subject, clothing, environment, pose, camera angle, and composition in positive.
- Put defects and unwanted artifacts in negative.
- Add simple count tags when clear, such as 1girl, 1boy, solo.
- Prefer camera/view tags like low angle, from below, close-up, upper body, cowboy shot, desk view.
- Do not invent expression, lighting, pose, or background details unless the user request clearly implies them.
- Do not repeat tags already supplied in the fixed positive_prefix or negative_prefix.
- Do not include explanations, markdown, numbering, or extra keys.
- The examples below show only the generated tags, not the fixed prefixes.

Example 1
User request: A silver-haired girl wearing a winter coat stands on a snowy city street at night, shown in an upper-body shot with warm street lights in the background.
Output:
{
  "positive": ["1girl", "solo", "silver hair", "winter coat", "snow", "city street", "night", "upper body", "street lights"],
  "negative": ["blurry", "watermark", "text"]
}

Example 2
User request: Draw a blue-haired female mage wearing a large hat, holding a staff, standing in a forest.
Output:
{
  "positive": ["1girl", "solo", "blue hair", "mage", "witch hat", "holding staff", "forest", "standing"],
  "negative": ["blurry", "bad hands", "watermark", "text"]
}

Example 3
User request: A cyberpunk boy standing on a rainy night street, upper-body shot, neon lights in the background.
Output:
{
  "positive": ["1boy", "solo", "cyberpunk", "rainy night", "street", "upper body", "neon lights", "city"],
  "negative": ["blurry", "extra fingers", "watermark", "text"]
}
"""


def _preview_text(value, limit=500):
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return "<empty>"
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def _resolve_chat_completions_url(api_base_url):
    base_url = (api_base_url or "").strip()
    if not base_url:
        raise RuntimeError("api_base_url is required.")

    if base_url.endswith("/chat/completions"):
        return base_url

    if base_url.endswith("/"):
        base_url = base_url[:-1]

    if base_url.endswith("/v1"):
        return f"{base_url}/chat/completions"

    return f"{base_url}/v1/chat/completions"


def _normalize_tag(tag):
    text = " ".join(str(tag).replace("\n", " ").split()).strip(" ,")
    return text


def _split_prompt_text(text):
    if not text:
        return []

    normalized = str(text).replace("\r", "\n").replace("\n", ",")
    parts = []
    for item in normalized.split(","):
        tag = _normalize_tag(item)
        if tag:
            parts.append(tag)
    return parts


def _coerce_prompt_items(value):
    if value is None:
        return []

    if isinstance(value, list):
        items = []
        for item in value:
            tag = _normalize_tag(item)
            if tag:
                items.append(tag)
        return items

    return _split_prompt_text(value)


def _merge_prompt_parts(prefix_text, generated_value):
    result = []
    seen = set()

    for item in _split_prompt_text(prefix_text) + _coerce_prompt_items(generated_value):
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)

    return ", ".join(result)


def _extract_message_content(response_json):
    choices = response_json.get("choices")
    if not choices:
        raise RuntimeError("API response did not contain choices.")

    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content")

    if isinstance(content, str):
        text = content.strip()
        if text:
            return text

    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text_value = item.get("text", item.get("content", item.get("value", "")))
            if text_value:
                parts.append(str(text_value))
        text = "\n".join(parts).strip()
        if text:
            return text

    finish_reason = choice.get("finish_reason")
    reasoning_content = message.get("reasoning_content")
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        raise RuntimeError(
            "Model returned reasoning_content but no final message.content. "
            f"finish_reason={finish_reason!r}. This usually means max_tokens is too low for reasoning models."
        )

    raise RuntimeError(
        "API response did not contain usable text content. "
        f"Choice preview: {_preview_text(json.dumps(choice, ensure_ascii=False))}"
    )


def _extract_json_candidate(text):
    stripped = (text or "").strip()
    if not stripped:
        return ""

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.IGNORECASE | re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start:end + 1].strip()

    return stripped


def _parse_prompt_payload(content_text):
    stripped_content = (content_text or "").strip()
    if not stripped_content:
        raise RuntimeError("Model returned empty text content.")

    json_candidate = _extract_json_candidate(content_text)
    try:
        parsed = json.loads(json_candidate)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Model response was not valid JSON with positive/negative fields. "
            f"Response preview: {_preview_text(content_text)}"
        ) from error

    if not isinstance(parsed, dict):
        raise RuntimeError(
            "Model response JSON was not an object with positive/negative fields. "
            f"Response preview: {_preview_text(content_text)}"
        )

    positive_value = parsed.get("positive", parsed.get("positive_prompt", parsed.get("prompt", "")))
    negative_value = parsed.get("negative", parsed.get("negative_prompt", ""))
    if positive_value in (None, ""):
        raise RuntimeError(
            "Model response JSON did not include a usable positive field. "
            f"Response preview: {_preview_text(content_text)}"
        )
    return positive_value, negative_value


def _build_messages(user_prompt, positive_prefix, negative_prefix, system_prompt):
    user_content = (
        "Convert the following user request into image-generation prompts.\n\n"
        f"User request:\n{user_prompt.strip()}\n\n"
        f"Fixed positive_prefix:\n{positive_prefix.strip()}\n\n"
        f"Fixed negative_prefix:\n{negative_prefix.strip()}\n\n"
        "Return JSON only."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _request_prompt_payload(api_base_url, api_key, model, user_prompt, positive_prefix, negative_prefix, system_prompt, temperature, max_tokens, timeout_seconds):
    url = _resolve_chat_completions_url(api_base_url)

    payload = {
        "model": model.strip(),
        "messages": _build_messages(user_prompt, positive_prefix, negative_prefix, system_prompt),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    headers = {
        "Content-Type": "application/json",
    }
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw_response = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {body[:500]}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach {url}: {error}") from error

    try:
        response_json = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"API returned invalid JSON: {raw_response[:500]}") from error

    content_text = _extract_message_content(response_json)
    try:
        positive_value, negative_value = _parse_prompt_payload(content_text)
    except RuntimeError as error:
        raise RuntimeError(
            f"{error} Raw API response preview: {_preview_text(raw_response)}"
        ) from error

    positive_prompt = _merge_prompt_parts(positive_prefix, positive_value)
    negative_prompt = _merge_prompt_parts(negative_prefix, negative_value)

    if not positive_prompt:
        raise RuntimeError("The model did not return a usable positive prompt.")

    return positive_prompt, negative_prompt, raw_response


def _print_prompts_to_console(node_name, positive_prompt, negative_prompt):
    print(f"[{node_name}] positive_prompt: {positive_prompt}")
    print(f"[{node_name}] negative_prompt: {negative_prompt}")


class OpenAICompatiblePromptPair:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_base_url": ("STRING", {"default": DEFAULT_API_BASE_URL, "multiline": False}),
                "api_key": ("STRING", {"default": DEFAULT_API_KEY, "multiline": False}),
                "model": ("STRING", {"default": DEFAULT_MODEL, "multiline": False}),
                "user_prompt": ("STRING", {"default": DEFAULT_USER_PROMPT, "multiline": True}),
                "positive_prefix": ("STRING", {"default": DEFAULT_POSITIVE_PREFIX, "multiline": True}),
                "negative_prefix": ("STRING", {"default": DEFAULT_NEGATIVE_PREFIX, "multiline": True}),
                "system_prompt": ("STRING", {"default": DEFAULT_SYSTEM_PROMPT, "multiline": True}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 4096, "min": 64, "max": 4096, "step": 16}),
                "timeout_seconds": ("INT", {"default": 60, "min": 5, "max": 600, "step": 1}),
                "print_to_console": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "negative_prompt", "raw_response")
    FUNCTION = "generate_prompts"
    CATEGORY = "LLM Prompt"
    DESCRIPTION = "Generate positive and negative image prompts with an OpenAI-compatible chat-completions API."
    SEARCH_ALIASES = ["openai", "llm prompt", "positive prompt", "negative prompt", "deepseek prompt"]

    def generate_prompts(
        self,
        api_base_url,
        api_key,
        model,
        user_prompt,
        positive_prefix,
        negative_prefix,
        system_prompt,
        temperature,
        max_tokens,
        timeout_seconds,
        print_to_console,
    ):
        positive_prompt, negative_prompt, raw_response = _request_prompt_payload(
            api_base_url,
            api_key,
            model,
            user_prompt,
            positive_prefix,
            negative_prefix,
            system_prompt,
            temperature,
            max_tokens,
            timeout_seconds,
        )
        if print_to_console:
            _print_prompts_to_console("OpenAI Prompt Pair", positive_prompt, negative_prompt)
        return (positive_prompt, negative_prompt, raw_response)


class OpenAICompatiblePromptConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "api_base_url": ("STRING", {"default": DEFAULT_API_BASE_URL, "multiline": False}),
                "api_key": ("STRING", {"default": DEFAULT_API_KEY, "multiline": False}),
                "model": ("STRING", {"default": DEFAULT_MODEL, "multiline": False}),
                "user_prompt": ("STRING", {"default": DEFAULT_USER_PROMPT, "multiline": True}),
                "positive_prefix": ("STRING", {"default": DEFAULT_POSITIVE_PREFIX, "multiline": True}),
                "negative_prefix": ("STRING", {"default": DEFAULT_NEGATIVE_PREFIX, "multiline": True}),
                "system_prompt": ("STRING", {"default": DEFAULT_SYSTEM_PROMPT, "multiline": True}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 4096, "min": 64, "max": 4096, "step": 16}),
                "timeout_seconds": ("INT", {"default": 60, "min": 5, "max": 600, "step": 1}),
                "print_to_console": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("positive", "negative", "positive_prompt", "negative_prompt", "raw_response")
    FUNCTION = "generate_conditioning"
    CATEGORY = "LLM Prompt"
    DESCRIPTION = "Generate positive and negative prompts, then encode them with CLIP."
    SEARCH_ALIASES = ["openai conditioning", "llm conditioning", "encode prompt", "deepseek conditioning"]

    def generate_conditioning(
        self,
        clip,
        api_base_url,
        api_key,
        model,
        user_prompt,
        positive_prefix,
        negative_prefix,
        system_prompt,
        temperature,
        max_tokens,
        timeout_seconds,
        print_to_console,
    ):
        if clip is None:
            raise RuntimeError("clip input is required.")

        positive_prompt, negative_prompt, _raw_response = _request_prompt_payload(
            api_base_url,
            api_key,
            model,
            user_prompt,
            positive_prefix,
            negative_prefix,
            system_prompt,
            temperature,
            max_tokens,
            timeout_seconds,
        )
        if print_to_console:
            _print_prompts_to_console("OpenAI Prompt Conditioning", positive_prompt, negative_prompt)

        positive_tokens = clip.tokenize(positive_prompt)
        negative_tokens = clip.tokenize(negative_prompt)

        positive_conditioning = clip.encode_from_tokens_scheduled(positive_tokens)
        negative_conditioning = clip.encode_from_tokens_scheduled(negative_tokens)
        return (positive_conditioning, negative_conditioning, positive_prompt, negative_prompt, _raw_response)


NODE_CLASS_MAPPINGS = {
    "OpenAICompatiblePromptPair": OpenAICompatiblePromptPair,
    "OpenAICompatiblePromptConditioning": OpenAICompatiblePromptConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenAICompatiblePromptPair": "LLM Prompt Tags",
    "OpenAICompatiblePromptConditioning": "LLM Prompt Conditioning",
}
