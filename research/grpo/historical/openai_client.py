"""Create an OpenAI client only when a feature needs it. Bring your own key."""
import os


def get_openai_client(api_base=None):
    """Read the caller's key at call time. Never store or print it."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    placeholders = {"your_openai_api_key", "your_api_key_here", "your_api_key",
                    "replace_me", "openai key", "openai_api_key", "<your_openai_api_key>"}
    if not api_key or api_key.lower() in placeholders:
        raise RuntimeError(
            "This feature requires your own OpenAI API key. Set OPENAI_API_KEY "
            "in the environment before running it. See the README for setup."
        )
    from openai import OpenAI

    options = {"api_key": api_key}
    if api_base:
        options["base_url"] = api_base
    return OpenAI(**options)
