"""Explain the required conversion before the project opens for editing."""

from cloudet.data.mark_planes.availability import MarkConversionRequired, require_mark_planes


def project_conversion_notice(root):
    """Return the conversion instructions when the project's records still need them."""
    try:
        require_mark_planes(root)
    except MarkConversionRequired as error:
        return str(error)
    return None
