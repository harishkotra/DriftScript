import io
import math
import os
import random
import re
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

load_dotenv()


PERSONALITIES: List[Tuple[str, str]] = [
    (
        "Dramatic Storyteller",
        "Every line feels cinematic, emotional, and larger-than-life. Uses vivid imagery and rising stakes.",
    ),
    (
        "Sarcastic Internet Troll",
        "Snarky, punchy, and mocking with playful contempt. Roasts the idea while still preserving core intent.",
    ),
    (
        "Overly Technical Scientist",
        "Hyper-precise, analytical, and jargon-heavy. Frames everything as systems, variables, optimization, and constraints.",
    ),
    (
        "Conspiracy Theorist",
        "Suspicious and pattern-obsessed. Suggests hidden agendas, shadow actors, and secret coordination.",
    ),
    (
        "Motivational Guru",
        "High-energy, inspirational, and self-help driven. Turns goals into destiny, mindset, and personal transformation.",
    ),
    (
        "Gen-Z Chaotic Meme Voice",
        "Unhinged internet energy, meme slang, rapid-fire rhythm, dramatic overreaction, and absurd confidence.",
    ),
    (
        "Minimalist Summarizer",
        "Sharp, stripped-down phrasing. Uses as few words as possible while retaining essential meaning.",
    ),
    (
        "Horror Narrator",
        "Creeping dread, ominous atmosphere, and unsettling implications. Makes ordinary ideas feel cursed.",
    ),
]

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "featherless": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "ollama": "llama3.1",
}

SYSTEM_TEMPLATE = """You are a rewriting agent with the following personality:
{personality}

Your task:
Rewrite the given text while preserving core meaning, but strongly reflect your personality.

Rules:
- Do NOT explain
- Do NOT mention you are an AI
- Keep it concise (max 3–5 sentences)
- Amplify tone and style significantly
{extra_rules}
"""


@dataclass
class StepResult:
    step_number: int
    personality_name: str
    personality_description: str
    model: str
    output_text: str
    elapsed_ms: int


class LLMError(RuntimeError):
    pass


def build_client(provider: str) -> OpenAI:
    provider = provider.lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise LLMError("Missing OPENAI_API_KEY")
        return OpenAI(api_key=api_key)

    if provider == "featherless":
        api_key = os.getenv("FEATHERLESS_API_KEY", "")
        base_url = os.getenv("FEATHERLESS_BASE_URL", "https://api.featherless.ai/v1")
        if not api_key:
            raise LLMError("Missing FEATHERLESS_API_KEY")
        return OpenAI(api_key=api_key, base_url=base_url)

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAI(api_key=os.getenv("OLLAMA_API_KEY", "ollama"), base_url=base_url)

    raise LLMError(f"Unsupported provider: {provider}")


def get_llm(provider: str, model: str):
    client = build_client(provider)

    def _invoke(system_prompt: str, user_prompt: str, temperature: float) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=220,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMError("Model returned empty content")
        return content.strip()

    return _invoke


def build_step_prompt(personality_desc: str, chaos_mode: bool, rng: random.Random) -> str:
    extra_rules = ""
    if chaos_mode:
        chaos_directives = [
            "- Occasionally twist framing into an unexpected metaphor.",
            "- Add one bold exaggeration while preserving the core meaning.",
            "- Introduce a subtle random tone shift mid-response.",
            "- Increase stylistic intensity and unpredictability.",
        ]
        pick = rng.sample(chaos_directives, k=2)
        extra_rules = "\n" + "\n".join(pick)

    return SYSTEM_TEMPLATE.format(personality=personality_desc, extra_rules=extra_rules)


def cleanup_output(text: str) -> str:
    text = text.strip().strip('"').strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def rewrite_step(
    text: str,
    personality_name: str,
    personality_desc: str,
    provider: str,
    model: str,
    chaos_mode: bool,
    seed: int,
    step_index: int,
) -> StepResult:
    rng = random.Random(seed + (step_index * 7919))
    system_prompt = build_step_prompt(personality_desc, chaos_mode, rng)
    user_prompt = f"Rewrite this text:\n{text}"

    base_temperature = 0.8 if chaos_mode else 0.55
    jitter = rng.uniform(0.08, 0.32) if chaos_mode else rng.uniform(0.0, 0.08)
    temperature = min(1.7, base_temperature + jitter)

    llm = get_llm(provider=provider, model=model)

    started = time.perf_counter()
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            output = llm(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
            elapsed = int((time.perf_counter() - started) * 1000)
            return StepResult(
                step_number=step_index + 1,
                personality_name=personality_name,
                personality_description=personality_desc,
                model=model,
                output_text=cleanup_output(output),
                elapsed_ms=elapsed,
            )
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.35)
            else:
                break

    raise LLMError(f"Step {step_index + 1} failed after retry: {last_exc}")


def choose_personality(step_index: int, rng: random.Random) -> Tuple[str, str]:
    base_idx = step_index % len(PERSONALITIES)
    if rng.random() < 0.45:
        return rng.choice(PERSONALITIES)
    return PERSONALITIES[base_idx]


def resolve_step_model(
    provider: str,
    default_model: str,
    mode: str,
    model_pool: List[str],
    step_index: int,
    rng: random.Random,
) -> str:
    if mode == "same_model":
        return default_model

    cleaned_pool = [m.strip() for m in model_pool if m.strip()]
    if cleaned_pool:
        return rng.choice(cleaned_pool)

    defaults = [default_model]
    if provider == "openai":
        defaults.extend(["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"])
    elif provider == "featherless":
        defaults.extend(
            [
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
                "mistralai/Mistral-7B-Instruct-v0.3",
                "Qwen/Qwen2.5-7B-Instruct",
            ]
        )
    elif provider == "ollama":
        defaults.extend(["llama3.1", "qwen2.5", "mistral"])

    return rng.choice(defaults)


def token_cosine_similarity(a: str, b: str) -> float:
    tokenize = lambda t: re.findall(r"\b\w+\b", t.lower())
    ca = Counter(tokenize(a))
    cb = Counter(tokenize(b))

    if not ca or not cb:
        return 0.0

    keys = set(ca) | set(cb)
    dot = sum(ca[k] * cb[k] for k in keys)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0

    return max(0.0, min(1.0, dot / (na * nb)))


def drift_score(original: str, final: str) -> Dict[str, float]:
    cosine = token_cosine_similarity(original, final)
    len_ratio = min(len(original), len(final)) / max(len(original), len(final)) if original and final else 0.0
    preservation = (0.7 * cosine) + (0.3 * len_ratio)
    drift = (1.0 - preservation) * 100
    return {
        "drift": max(0.0, min(100.0, drift)),
        "similarity": cosine * 100,
        "length_ratio": len_ratio * 100,
    }


def highlight_word_diff(before: str, after: str) -> Tuple[str, str]:
    before_tokens = before.split()
    after_tokens = after.split()

    before_set = {w.lower().strip(".,!?;:\"'()[]{}") for w in before_tokens}
    after_set = {w.lower().strip(".,!?;:\"'()[]{}") for w in after_tokens}

    def style_tokens(tokens: List[str], own_set: set, other_set: set, add_color: str):
        rendered = []
        for token in tokens:
            key = token.lower().strip(".,!?;:\"'()[]{}")
            if key and key not in other_set:
                rendered.append(f"<span style='background:{add_color};padding:1px 3px;border-radius:4px'>{token}</span>")
            else:
                rendered.append(token)
        return " ".join(rendered)

    before_html = style_tokens(before_tokens, before_set, after_set, "#fde68a")
    after_html = style_tokens(after_tokens, after_set, before_set, "#bfdbfe")
    return before_html, after_html


def run_chain(
    input_text: str,
    steps: int,
    provider: str,
    default_model: str,
    model_mode: str,
    random_model_pool: List[str],
    chaos_mode: bool,
    seed: int,
) -> Tuple[List[StepResult], str]:
    results: List[StepResult] = []
    current_text = input_text.strip()
    rng = random.Random(seed)

    for i in range(steps):
        personality_name, personality_desc = choose_personality(i, rng)
        model = resolve_step_model(
            provider=provider,
            default_model=default_model,
            mode=model_mode,
            model_pool=random_model_pool,
            step_index=i,
            rng=rng,
        )
        step = rewrite_step(
            text=current_text,
            personality_name=personality_name,
            personality_desc=personality_desc,
            provider=provider,
            model=model,
            chaos_mode=chaos_mode,
            seed=seed,
            step_index=i,
        )
        results.append(step)
        current_text = step.output_text

    return results, current_text


def make_share_card(
    original: str,
    final: str,
    chain: List[StepResult],
    drift: float,
    provider: str,
) -> str:
    chain_lines = [f"{item.step_number}. {item.personality_name}: {item.output_text}" for item in chain]
    return (
        "DRIFTSCRIPT - AI TELEPHONE GAME\n"
        f"Provider: {provider}\n"
        f"Drift Score: {drift:.1f}%\n\n"
        f"Original: {original}\n\n"
        f"Final: {final}\n\n"
        "Chain:\n"
        + "\n".join(chain_lines)
        + "\n\nTry it: remix your prompt and watch it mutate."
    )


def render_copy_button(text: str, button_label: str = "Copy Result") -> None:
    escaped = (
        text.replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("</", "<\\/")
    )
    html = f"""
    <div style=\"margin: 6px 0 12px 0;\">
      <button onclick=\"navigator.clipboard.writeText(`{escaped}`); this.innerText='Copied'; setTimeout(()=>this.innerText='{button_label}',1200);\"
              style=\"padding:8px 12px;border:1px solid #d0d7de;background:#f6f8fa;border-radius:8px;cursor:pointer;font-weight:600;\">{button_label}</button>
    </div>
    """
    st.components.v1.html(html, height=48)


def generate_share_image(share_text: str) -> bytes:
    width = 1200
    padding = 56
    line_height = 38
    font = ImageFont.load_default()

    wrapped_lines: List[str] = []
    for raw in share_text.splitlines():
        wrapped_lines.extend(textwrap.wrap(raw, width=80) or [""])

    height = max(700, (len(wrapped_lines) * line_height) + (padding * 2))
    img = Image.new("RGB", (width, height), color=(246, 250, 254))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((24, 24, width - 24, height - 24), radius=26, outline=(148, 163, 184), width=3, fill=(255, 255, 255))
    draw.text((padding, 42), "DriftScript Share Card", fill=(17, 24, 39), font=font)

    y = 88
    for line in wrapped_lines:
        draw.text((padding, y), line, fill=(31, 41, 55), font=font)
        y += line_height

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "leaderboard" not in st.session_state:
        st.session_state.leaderboard = []
    if "last_run" not in st.session_state:
        st.session_state.last_run = None


def provider_badges() -> None:
    st.caption(
        "Providers: OpenAI (default), Featherless (OpenAI-compatible), Ollama (local). "
        "Set env vars before running."
    )


def main() -> None:
    st.set_page_config(page_title="DriftScript - AI Telephone Game", layout="wide")
    init_state()

    st.title("DriftScript")
    st.subheader("AI Telephone Game")
    provider_badges()

    with st.sidebar:
        st.header("Configuration")
        provider = st.selectbox("Provider", options=["openai", "featherless", "ollama"], index=0)
        default_model = st.text_input("Default model", value=DEFAULT_MODELS[provider])
        model_mode = st.radio(
            "Model routing",
            options=["same_model", "random_per_step"],
            format_func=lambda x: "Same model for all steps" if x == "same_model" else "Randomized per step",
            horizontal=False,
        )
        model_pool_raw = st.text_area(
            "Random model pool (optional, comma-separated)",
            value="",
            help="Used only when 'Randomized per step' is selected.",
        )

        st.markdown("---")
        chaos_mode = st.toggle("Chaos Mode", value=True)
        steps = st.slider("Number of steps", min_value=3, max_value=10, value=6)
        seed = st.number_input("Seed", min_value=1, max_value=999999, value=1337, step=1)
        st.markdown("---")
        st.markdown("[Built By Harish Kotra](https://harishkotra.me)")
        st.markdown("[Checkout my other builds](https://dailybuild.xyz)")

    input_text = st.text_area(
        "Enter your starting prompt",
        value="Start a small coffee shop in Bangalore",
        height=120,
    )

    run_col, remix_col = st.columns([1, 1])
    run_clicked = run_col.button("Run Drift Chain", type="primary", use_container_width=True)
    remix_clicked = remix_col.button("Remix", use_container_width=True)

    should_run = run_clicked or remix_clicked
    if remix_clicked and st.session_state.last_run:
        last = st.session_state.last_run
        input_text = last["input_text"]
        provider = last["provider"]
        default_model = last["default_model"]
        model_mode = last["model_mode"]
        model_pool_raw = last["model_pool_raw"]
        steps = last["steps"]
        chaos_mode = True
        seed = random.randint(1, 999999)

    if should_run:
        if not input_text.strip():
            st.error("Please enter a starting prompt.")
            st.stop()

        random_model_pool = [m.strip() for m in model_pool_raw.split(",") if m.strip()]

        with st.spinner("Running AI chain..."):
            started = time.time()
            try:
                chain, final_text = run_chain(
                    input_text=input_text,
                    steps=steps,
                    provider=provider,
                    default_model=default_model.strip(),
                    model_mode=model_mode,
                    random_model_pool=random_model_pool,
                    chaos_mode=chaos_mode,
                    seed=int(seed),
                )
            except Exception as exc:
                st.error(f"Chain failed: {exc}")
                st.stop()
            elapsed = time.time() - started

        metrics = drift_score(input_text, final_text)
        share_card = make_share_card(
            original=input_text,
            final=final_text,
            chain=chain,
            drift=metrics["drift"],
            provider=provider,
        )

        st.session_state.last_run = {
            "input_text": input_text,
            "provider": provider,
            "default_model": default_model,
            "model_mode": model_mode,
            "model_pool_raw": model_pool_raw,
            "steps": steps,
            "chaos_mode": chaos_mode,
            "seed": int(seed),
            "final_text": final_text,
            "share_card": share_card,
            "chain": chain,
            "drift": metrics["drift"],
            "elapsed": elapsed,
        }

        st.session_state.history.insert(
            0,
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "input": input_text,
                "final": final_text,
                "drift": metrics["drift"],
                "steps": steps,
                "provider": provider,
            },
        )
        st.session_state.history = st.session_state.history[:20]

    last_run = st.session_state.last_run
    if not last_run:
        st.info("Enter a prompt and run the chain to see DriftScript in action.")
        return

    chain: List[StepResult] = last_run["chain"]
    final_text: str = last_run["final_text"]
    input_text: str = last_run["input_text"]
    drift_value: float = last_run["drift"]

    st.markdown("### Drift Indicator")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Drift Score", f"{drift_value:.1f}%")
    m2.metric("Similarity", f"{drift_score(input_text, final_text)['similarity']:.1f}%")
    m3.metric("Length Match", f"{drift_score(input_text, final_text)['length_ratio']:.1f}%")
    m4.metric("Runtime", f"{last_run['elapsed']:.2f}s")

    st.progress(min(1.0, drift_value / 100.0), text="Meaning Drift")

    st.markdown("### Before vs After")
    left, right = st.columns(2)
    before_html, after_html = highlight_word_diff(input_text, final_text)

    with left:
        st.markdown("**Original Prompt**")
        st.markdown(f"<div style='line-height:1.8'>{before_html}</div>", unsafe_allow_html=True)
    with right:
        st.markdown("**Final Output**")
        st.markdown(f"<div style='line-height:1.8'>{after_html}</div>", unsafe_allow_html=True)

    st.markdown("### Chain View")
    for step in chain:
        title = f"Step {step.step_number}: {step.personality_name} ({step.model})"
        with st.expander(title, expanded=(step.step_number <= 2)):
            st.caption(step.personality_description)
            st.write(step.output_text)
            st.caption(f"Latency: {step.elapsed_ms} ms")

    st.markdown("### Shareability")
    render_copy_button(final_text, button_label="Copy Final Output")

    share_card = last_run["share_card"]
    st.text_area("Generate Share Card", value=share_card, height=230)
    render_copy_button(share_card, button_label="Copy Share Card")

    png_bytes = generate_share_image(share_card)
    st.download_button(
        "Export Share Card as PNG",
        data=png_bytes,
        file_name="driftscript_share_card.png",
        mime="image/png",
        use_container_width=False,
    )

    st.markdown("### Leaderboard (Local Session)")
    add_leader = st.button("Add Final Output to Leaderboard")
    if add_leader:
        st.session_state.leaderboard.append(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "prompt": input_text,
                "output": final_text,
                "drift": round(drift_value, 1),
            }
        )

    if st.session_state.leaderboard:
        leaderboard_rows = sorted(st.session_state.leaderboard, key=lambda x: x["drift"], reverse=True)[:10]
        st.dataframe(leaderboard_rows, use_container_width=True)
    else:
        st.caption("No leaderboard entries yet.")

    st.markdown("### Session History")
    if st.session_state.history:
        st.dataframe(st.session_state.history, use_container_width=True)
    else:
        st.caption("No runs yet.")


if __name__ == "__main__":
    main()
