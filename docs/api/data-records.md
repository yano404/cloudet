# Project records

Use the typed read and write functions for known records. The generic functions apply the documented format and version.

::: cloudet.data.records
    options:
      members: [RecordFormat, read_record, write_record]

::: cloudet.data.scans
    options:
      show_root_docstring: false
      members: [DevicePosition, Scan, ScanSet, load_scans, save_scans, resolve_cloud_path]

::: cloudet.data.marker_types
    options:
      members: [Observation, MarkerSet]

::: cloudet.data.markers
    options:
      show_root_docstring: false
      members: [load_markers, save_markers]

::: cloudet.data.settings
