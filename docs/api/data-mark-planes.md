# Mark plane records

Each saved plane names its fitted geometry and its point attachments in the scan's exported coordinates. The point indices address the original scan vertices.

::: cloudet.data.mark_planes.files
    options:
      members: [scan_plane_files, scan_plane_docs, commit_planes]

::: cloudet.data.mark_planes.reader
    options:
      members: [PlaneFiles, read_plane_record]

Cloudet reports unsupported Mark Group records when opening a project. The saved Group files remain in place.
