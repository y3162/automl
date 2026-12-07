"""Values shared by the Store, its writer, and the CLI."""

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal


ACTIVE = ("accepted", "running")
TERMINAL = ("succeeded", "failed", "interrupted")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class Error(Exception):
    """A Store operation or output failure with a machine-readable reason."""

    def __init__(
        self, code: str, detail: str, *, acceptance: str | None = None,
        operation: str | None = None, request_id: str | None = None, result: dict | None = None,
    ):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.acceptance = acceptance
        self.operation = operation
        self.request_id = request_id
        self.result = result

    def as_dict(self):
        fields = {"code": self.code, "detail": self.detail}
        for key in ("acceptance", "operation", "request_id", "result"):
            value = getattr(self, key)
            if value is not None:
                fields[key] = value
        return fields


@dataclass(frozen=True)
class Result:
    payload: dict
    blobs: dict[str, bytes | None] = field(default_factory=dict)


def invalid(detail: str) -> Error:
    return Error("invalid_request", detail)


def integer(value, field, *, minimum=None) -> int:
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise invalid(f"{field} must be a signed 64-bit integer.")
    if minimum is not None and value < minimum:
        raise invalid(f"{field} must be at least {minimum}.")
    return value


def nonempty(value, field) -> str:
    if not isinstance(value, str) or not value:
        raise invalid(f"{field} must be a nonempty string.")
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise invalid(f"{field} must be valid UTF-8.") from error
    return value


def digest_text(value, field) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise invalid(f"{field} must be a lowercase hexadecimal SHA-256 digest.")
    return value


def digest_bytes(data, field="Blob content") -> str:
    if not isinstance(data, bytes):
        raise invalid(f"{field} must be bytes.")
    return hashlib.sha256(data).hexdigest()


def object_fields(value, field, *, required=(), optional=()) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise invalid(f"{field} must be an object with string keys.")
    missing = sorted(set(required) - value.keys())
    if missing:
        raise invalid(f"{field} is missing required fields {', '.join(missing)}.")
    extra = sorted(value.keys() - (set(required) | set(optional)))
    if extra:
        raise invalid(f"{field} contains unknown fields {', '.join(map(ascii, extra))}.")
    return value


def _float_text(value: float) -> str:
    if not math.isfinite(value):
        raise invalid("JSON numbers must be finite.")
    if value == 0:
        return "-0.0" if math.copysign(1, value) < 0 else "0.0"

    # repr supplies the nearest decimal with the fewest round-tripping
    # significant digits, with ties rounded to even.
    mantissa, _, exponent = repr(abs(value)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    coefficient = (whole + fraction).lstrip("0")
    digits = coefficient.rstrip("0")
    power = int(exponent or "0") - len(fraction) + len(coefficient) - len(digits)
    point = len(digits) + power
    if point <= 0:
        fixed = "0." + "0" * -point + digits
    elif point >= len(digits):
        fixed = digits + "0" * (point - len(digits)) + ".0"
    else:
        fixed = digits[:point] + "." + digits[point:]

    exponential = f"{digits}e{power}"
    encoded = fixed if len(fixed) <= len(exponential) else exponential
    return ("-" if value < 0 else "") + encoded


def _json(value, stack: set[int]) -> str:
    if isinstance(value, float):
        return _float_text(float(value))
    if value is None or isinstance(value, (str, bool)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        integer_value = int(value)
        try:
            return str(integer_value)
        except ValueError:
            # The interpreter may cap integer-to-text conversions. JSON
            # values have no signed-64-bit or digit limit.
            return format(Decimal(integer_value), "f")
    if not isinstance(value, (list, dict)):
        raise invalid(f"JSON does not support values of type {type(value).__name__}.")

    identity = id(value)
    if identity in stack:
        raise invalid("JSON arrays and objects must be acyclic.")
    stack.add(identity)
    try:
        if isinstance(value, list):
            return "[" + ",".join(_json(item, stack) for item in value) + "]"
        if any(not isinstance(key, str) for key in value):
            raise invalid("JSON object keys must be strings.")
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + _json(value[key], stack)
            for key in sorted(value)
        ) + "}"
    finally:
        stack.remove(identity)


def json_text(value) -> str:
    """Encode a JSON value canonically while keeping integers and floats distinct."""
    try:
        encoded = _json(value, set())
        encoded.encode("utf-8")
        return encoded
    except (ValueError, RecursionError) as error:
        raise invalid("JSON must be representable as a UTF-8 value.") from error


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise invalid(f"JSON object has a duplicate key {ascii(key)}.")
        value[key] = item
    return value


def _infinite(_):
    raise invalid("JSON numbers must be finite.")


def _parse_integer(text):
    try:
        return int(text)
    except ValueError:
        return int(Decimal(text))


def parse_json(text: str):
    """Decode input JSON and reject duplicate keys, nonfinite values and invalid Unicode."""
    if not isinstance(text, str):
        raise invalid("JSON input must be text.")
    try:
        value = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_infinite, parse_int=_parse_integer,
        )
    except (ValueError, RecursionError) as error:
        raise invalid(f"JSON syntax is invalid ({error}).") from error
    json_text(value)
    return value


def stored_json(value, field):
    try:
        return parse_json(value)
    except Error as error:
        raise Error("invalid_store", f"Stored {field} must contain valid JSON.") from error
