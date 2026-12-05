from math import isfinite


class CatalogQueryError(RuntimeError):
    """A catalog request failed after its configured retry attempts."""


def coordinate_key(ra, dec):
    """Return the six-decimal coordinate key used by catalog progress files."""
    return f'{float(ra):.6f},{float(dec):.6f}'


def finite_or_none(value):
    """Return a finite catalog scalar or None without coercing masked values."""
    try:
        if bool(getattr(value, 'mask', False)):
            return None
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted if isfinite(converted) else None
