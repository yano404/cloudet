"""Encode the operator's saved face decisions and their point attachments."""

from dataclasses import asdict

from cloudet.data.face_decisions import FaceApproval, FaceDecisions, FaceExclusion


def decision_records(decisions, write_source):
    """Encode choices, using the face's shared point attachment writer."""
    result = {}
    if decisions.excluded_scans:
        result["excluded_scans"] = {scan: asdict(reason) for scan, reason in decisions.excluded_scans.items()}
    if decisions.excluded_regions:
        result["excluded_regions"] = [
            {"region": write_source(source), "reason": asdict(reason)}
            for source, reason in decisions.excluded_regions
        ]
    if decisions.scope is not None:
        result["scope"] = [write_source(source) for source in decisions.scope]
        result["scope_photo"] = list(decisions.scope_photo)
    if decisions.approved is not None:
        result["approved"] = asdict(decisions.approved)
    if decisions.split_from is not None:
        result["split_from"] = decisions.split_from
    if decisions.excluded_marks:
        result["excluded_marks"] = [list(mark) for mark in decisions.excluded_marks]
    return result


def read_decisions(doc, read_source):
    """Read choices and validate references to their original point arrays."""
    return FaceDecisions(
        excluded_scans={scan: FaceExclusion(**reason) for scan, reason in doc.get("excluded_scans", {}).items()},
        excluded_regions=tuple((read_source(item["region"]), FaceExclusion(**item["reason"]))
                               for item in doc.get("excluded_regions", ())),
        scope=tuple(map(read_source, doc["scope"])) if "scope" in doc else None,
        scope_photo=tuple(doc.get("scope_photo", ())),
        approved=FaceApproval(**doc["approved"]) if "approved" in doc else None,
        split_from=doc.get("split_from"),
        excluded_marks=tuple((str(scan), int(plane)) for scan, plane in doc.get("excluded_marks", ())),
    )


def decision_attachments(doc):
    """Yield every persisted set of vertices used to restrict or exclude a region."""
    yield from doc.get("scope", ())
    yield from (item["region"] for item in doc.get("excluded_regions", ()))
