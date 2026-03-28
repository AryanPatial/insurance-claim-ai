"""
tools/translator.py
Responsibility: Language detection and translation for multilingual QA.
Functions only — each call is a stateless operation.
"""

from typing import Optional
from loguru import logger

# ISO 639-1 codes for supported languages
SUPPORTED_LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "zh-cn": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "hi": "Hindi",
    "tr": "Turkish",
    "pl": "Polish",
}


def detect_language(text: str) -> str:
    """
    Detect the language of a text string.
    Returns an ISO 639-1 code (e.g. 'en', 'es', 'fr').
    Falls back to 'en' on failure.
    """
    if not text or not text.strip():
        return "en"

    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 42  # Deterministic results
        lang = detect(text)
        logger.debug(f"Detected language: {lang} for text: '{text[:40]}…'")
        return lang
    except Exception as exc:
        logger.warning(f"Language detection failed: {exc}. Defaulting to 'en'.")
        return "en"


def translate_text(
    text: str,
    source_lang: str,
    target_lang: str = "en",
) -> str:
    """
    Translate text from source_lang to target_lang.
    Returns original text if languages are the same or translation fails.
    Uses deep-translator (Google Translate backend, no API key required).
    """
    if not text or not text.strip():
        return text

    # Normalise: langdetect returns 'zh-cn', deep-translator needs 'zh-CN'
    source = _normalise_lang_code(source_lang)
    target = _normalise_lang_code(target_lang)

    if source == target:
        return text

    try:
        from deep_translator import GoogleTranslator

        translated = GoogleTranslator(source=source, target=target).translate(text)
        logger.debug(f"Translated {source} → {target}: '{text[:40]}…'")
        return translated or text
    except Exception as exc:
        logger.warning(f"Translation failed ({source} → {target}): {exc}. Returning original.")
        return text


def get_language_name(lang_code: str) -> str:
    """Return human-readable language name for a language code."""
    return SUPPORTED_LANGUAGES.get(lang_code.lower(), lang_code)


def _normalise_lang_code(code: str) -> str:
    """Map langdetect codes to deep-translator compatible codes."""
    mapping = {
        "zh-cn": "zh-CN",
        "zh-tw": "zh-TW",
        "auto": "auto",
    }
    return mapping.get(code.lower(), code)
