# Mark plane records

Each saved plane names its fitted geometry and its point attachments in the scan's exported coordinates. The point indices address the original scan vertices.

::: cloudet.data.mark_planes.files
    options:
      members: [scan_plane_files, scan_plane_docs, commit_planes]

::: cloudet.data.mark_planes.reader
    options:
      members: [PlaneFiles, read_plane_record]

For projects with old Group records, run `cloudet convert-project` with the project closed. The conversion keeps the original Group folders under `.before-mark-plane-conversion`.
