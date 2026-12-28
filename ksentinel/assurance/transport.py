"""Optional chat adapter with bounded responses, retries and usage accounting."""
import json
import http.client
import math
import re
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .policy import strict_json

MAX_RESPONSE_BYTES = 128 * 1024
RETRYABLE = {429, 502, 503, 504}


class ModelError(Exception):
    def __init__(self, code, metrics):
        super().__init__(code)
        self.code, self.metrics = code, metrics


@dataclass(frozen=True)
class Completion:
    text: str
    metrics: dict


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class ChatEndpoint:
    def __init__(self, url, model, *, token=None, timeout=20, attempts=2, max_tokens=128,
                 price_in=None, price_out=None):
        parts = urlsplit(url)
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if (not parts.hostname or (parts.scheme != "https" and not (parts.scheme == "http" and local))
                or parts.username is not None or parts.password is not None or parts.fragment or parts.query):
            raise ValueError("use HTTPS or a loopback HTTP endpoint without credentials in the URL")
        if (not model or not 0 < timeout <= 120 or not 1 <= attempts <= 4
                or not 1 <= max_tokens <= 4096):
            raise ValueError("invalid model, timeout, attempt count or token limit")
        for price in (price_in, price_out):
            if price is not None and (not math.isfinite(price) or price < 0):
                raise ValueError("prices must be finite and nonnegative")
        self.url, self.model, self.token = url, model, token
        self.timeout, self.attempts, self.max_tokens = timeout, attempts, max_tokens
        self.price_in, self.price_out = price_in, price_out
        self.opener = build_opener(NoRedirects())

    def complete(self, messages):
        start = time.monotonic()
        prompt_tokens = completion_tokens = None
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        body = json.dumps({"messages": messages, "model": self.model,
                           "temperature": 0, "max_tokens": self.max_tokens}).encode()

        def metrics():
            cost = None
            if None not in (prompt_tokens, completion_tokens, self.price_in, self.price_out) and used == 1:
                cost = (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000
            return {"attempts": used, "latency_ms": round((time.monotonic() - start) * 1000, 2),
                    "input_tokens": prompt_tokens, "output_tokens": completion_tokens,
                    "estimated_cost_usd": cost, "usage_may_exclude_failed_attempts": used > 1}

        code = "provider_unavailable"
        for used in range(1, self.attempts + 1):
            remaining = self.timeout - (time.monotonic() - start)
            if remaining <= 0:
                used -= 1
                break
            try:
                req = Request(self.url, data=body, headers=headers)
                with self.opener.open(req, timeout=remaining) as response:
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise ModelError("provider_response_too_large", metrics())
                value = strict_json(raw)
                usage = value.get("usage") or {}
                input_count, output_count = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if all(type(n) is int and 0 <= n <= 10**9 for n in (input_count, output_count)):
                    prompt_tokens, completion_tokens = input_count, output_count
                content = value["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("missing text")
                return Completion(content, metrics())
            except HTTPError as exc:
                code = f"provider_http_{exc.code}"
                retry_after = exc.headers.get("Retry-After", "")
                exc.close()
                if exc.code not in RETRYABLE:
                    break
                if re.fullmatch(r"[0-9]{1,4}", retry_after):
                    delay = max(0.25 * 2 ** (used - 1), int(retry_after))
                elif retry_after:
                    break
                else:
                    delay = 0.25 * 2 ** (used - 1)
            except (TimeoutError, URLError, OSError, http.client.HTTPException):
                code = "provider_unavailable"
                delay = 0.25 * 2 ** (used - 1)
            except (ValueError, RecursionError, AttributeError, KeyError, IndexError, TypeError):
                code = "invalid_provider_response"
                break
            if used >= self.attempts or time.monotonic() - start + delay >= self.timeout:
                break
            time.sleep(delay)
        raise ModelError(code, metrics())
