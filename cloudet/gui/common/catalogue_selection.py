"""Translate catalogue row data to the project's typed selection."""

from cloudet.gui.project_selection import FaceInputKey, FaceKey, MarkerKey, ObjectKey, PhotoPointKey, ReferenceConeKey


CATALOGUE_TYPES = (ObjectKey, FaceKey, FaceInputKey, PhotoPointKey, ReferenceConeKey, MarkerKey)
MEASURE_TYPES = (ObjectKey, FaceKey, FaceInputKey)
