function uniqueStrings(list) {
  const out = [];
  const seen = new Set();
  for (const raw of list) {
    const val = typeof raw === "string" ? raw.trim() : "";
    if (!val || seen.has(val)) continue;
    seen.add(val);
    out.push(val);
  }
  return out;
}

export function resolveTrustLabel(s) {
  if (!s) return "";
  const isConflict = Boolean(s.has_fee_conflict ?? s.metadata?.has_fee_conflict);
  const rawFile = s.file_name || s.source_file || s.metadata?.source_file || "";
  const fileName = rawFile ? rawFile.split(/[\\/]/).pop() : "";
  const classification = s.source_classification || s.metadata?.source_classification || "";
  const reliability = s.source_reliability || s.metadata?.source_reliability || "";
  const isConfirmedPolicy = Boolean(s.is_confirmed_policy ?? s.metadata?.is_confirmed_policy) && !isConflict;
  const isArchived = Boolean(s.is_archived ?? s.metadata?.is_archived);
  const isFuture = Boolean(s.is_future ?? s.metadata?.is_future);

  if (s.source_badge && !(isConflict && s.source_badge === "Official Policy")) {
    return s.source_badge;
  }

  if (isFuture) return "Scheduled";
  if (isArchived) return "Archived";
  if (classification === "official_faculty_profile") return "Faculty Profile";
  if (
    classification === "official_syllabus" ||
    classification === "official_curriculum_list" ||
    fileName === "syllabi.json" ||
    fileName === "syllabi_clean.json"
  ) {
    return "Official Syllabus / Curriculum";
  }
  if (classification === "official_placement_info") return "Placement Info";
  if (classification === "official_datesheet") return "Official Datesheet";
  if (classification === "official_notice" && !isConfirmedPolicy) return "Official Notice";
  if (isConfirmedPolicy) return "Official Policy";
  if (classification === "dynamic_web" || reliability === "dynamic_unverified" || reliability === "unverified") {
    return "Unverified Web";
  }
  if (classification === "third_party" || reliability === "third_party_unverified") {
    return "Third-Party Info";
  }
  if (reliability === "verified_official") return "Official Record";
  return "";
}

export function deduplicateSources(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return [];
  const byParent = [];
  const seenParent = new Map();

  for (const s of sources) {
    if (!s || typeof s !== "object") continue;
    const rawFile = s.file_name || s.source_file || s.metadata?.source_file || "";
    const fileName = rawFile ? rawFile.split(/[\\/]/).pop() : "GNDEC Record";
    const section = s.section || s.metadata?.section || "";
    const docUrl = s.doc_url || s.metadata?.doc_url || s.metadata?.url || "";
    const pageRef = s.page_ref || s.metadata?.page_ref || "";
    const trustLabel = resolveTrustLabel(s);
    const hasFeeConflict = Boolean(s.has_fee_conflict ?? s.metadata?.has_fee_conflict);
    const parentId = (s.parent_doc_id || s.metadata?.parent_doc_id || "").trim();
    const origId = (s.original_record_id || s.metadata?.original_record_id || parentId || "").trim();
    const qText = (s.question || s.metadata?.question || s.title || s.metadata?.title || "").trim();

    const recordIds = uniqueStrings([
      ...(Array.isArray(s.record_ids) ? s.record_ids : []),
      origId,
    ]);
    const recordTitles = uniqueStrings([
      ...(Array.isArray(s.record_titles) ? s.record_titles : []),
      qText,
    ]);

    const item = {
      ...s,
      file_name: s.file_name || fileName,
      source_badge: trustLabel || s.source_badge || "",
      has_fee_conflict: hasFeeConflict,
      record_ids: recordIds,
      record_titles: recordTitles,
      record_count: Number(s.record_count || Math.max(1, recordIds.length)),
      chunk_count: Number(s.chunk_count || 1),
    };

    const isSingleParent = parentId && item.record_count <= 1 && !s.group_key;
    if (isSingleParent && seenParent.has(parentId)) {
      const existing = seenParent.get(parentId);
      existing.chunk_count = Number(existing.chunk_count || 1) + Number(item.chunk_count || 1);
      existing.record_titles = uniqueStrings([...(existing.record_titles || []), ...(item.record_titles || [])]);
      existing.record_ids = uniqueStrings([...(existing.record_ids || []), ...(item.record_ids || [])]);
      continue;
    }
    if (isSingleParent) {
      seenParent.set(parentId, item);
    }
    byParent.push(item);
  }

  // Group any remaining visually-identical cards across distinct records while preserving record IDs & titles
  const grouped = [];
  const seenVis = new Map();
  for (const item of byParent) {
    const fileName = item.file_name || "GNDEC Record";
    const section = item.section || "";
    const docUrl = item.doc_url || "";
    const trustLabel = item.source_badge || resolveTrustLabel(item);
    const pageRef = item.page_ref || "";
    const visKey = `${fileName}|${section}|${docUrl}|${trustLabel}|${pageRef}|${item.has_fee_conflict ? "c" : "ok"}`;

    if (seenVis.has(visKey)) {
      const existing = seenVis.get(visKey);
      existing.chunk_count = Number(existing.chunk_count || 1) + Number(item.chunk_count || 1);
      existing.record_ids = uniqueStrings([...(existing.record_ids || []), ...(item.record_ids || [])]);
      existing.record_titles = uniqueStrings([...(existing.record_titles || []), ...(item.record_titles || [])]);
      existing.record_count = Math.max(
        Number(existing.record_count || 1) + Number(item.record_count || 1),
        existing.record_ids.length
      );
      if (existing.record_titles.length === 1) {
        existing.question = existing.record_titles[0];
      } else if (existing.record_titles.length > 1) {
        const preview = existing.record_titles.slice(0, 2).map((t) => t.slice(0, 70)).join(" · ");
        existing.question =
          existing.record_titles.length > 2
            ? `${preview} · +${existing.record_titles.length - 2} more`
            : preview;
      }
      continue;
    }

    seenVis.set(visKey, item);
    grouped.push(item);
  }

  return grouped.map((g, i) => ({ ...g, index: i + 1 }));
}
