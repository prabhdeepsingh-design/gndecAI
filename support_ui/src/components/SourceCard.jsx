import { AlertTriangle, ExternalLink, FileText, Folder } from "lucide-react";
import { deduplicateSources, resolveTrustLabel } from "../utils/sources";

export { deduplicateSources, resolveTrustLabel };

export default function SourceCard({ s, index }) {
  const rawFile = s.file_name || s.source_file || s.metadata?.source_file || "";
  const fileName = rawFile ? rawFile.split(/[\\/]/).pop() : "GNDEC Record";

  const recordTitles = Array.isArray(s.record_titles) ? s.record_titles.filter(Boolean) : [];
  const recordIds = Array.isArray(s.record_ids)
    ? s.record_ids.filter(Boolean)
    : s.original_record_id
      ? [s.original_record_id]
      : s.parent_doc_id
        ? [s.parent_doc_id]
        : [];
  const displayTitle =
    s.question ||
    (recordTitles.length > 0 ? recordTitles.join(" · ") : "") ||
    s.metadata?.question ||
    s.title ||
    s.metadata?.title ||
    "";
  const displaySection = s.section || s.metadata?.section || "";
  const pageRef = s.page_ref || s.metadata?.page_ref || "";
  const lastUpdated = s.last_updated || s.metadata?.last_updated || "";
  const chunkCount = Number(s.chunk_count || 1);
  const recordCount = Number(s.record_count || 1);
  const trustLabel = resolveTrustLabel(s);
  const hasFeeConflict = Boolean(s.has_fee_conflict ?? s.metadata?.has_fee_conflict);
  const feeConflictNote = s.fee_conflict_note || s.metadata?.fee_conflict_note || "";

  const candidateUrl = s.doc_url || s.metadata?.doc_url || s.metadata?.url || "";
  const verifiedUrl =
    typeof candidateUrl === "string" &&
    (candidateUrl.startsWith("http://") || candidateUrl.startsWith("https://"))
      ? candidateUrl
      : "";

  const isDoc =
    verifiedUrl.endsWith(".pdf") ||
    verifiedUrl.endsWith(".docx") ||
    verifiedUrl.endsWith(".doc");

  const metaSummary = [
    pageRef ? `Ref: ${pageRef}` : "",
    lastUpdated ? `Date: ${lastUpdated}` : "",
    recordCount > 1 ? `${recordCount} records` : "",
    chunkCount > 1 && chunkCount !== recordCount ? `${chunkCount} sections` : chunkCount > 1 && recordCount === 1 ? `${chunkCount} sections` : "",
  ]
    .filter(Boolean)
    .join(" · ");

  const fullTitleTooltip = [
    ...recordTitles,
    recordIds.length > 0 ? `IDs: ${recordIds.join(", ")}` : "",
    feeConflictNote,
  ]
    .filter(Boolean)
    .join("\n");

  const shortRecordIdLabel =
    recordIds.length > 1
      ? `IDs: ${recordIds.slice(0, 2).join(", ")}${recordIds.length > 2 ? ` +${recordIds.length - 2}` : ""}`
      : recordIds.length === 1
        ? `ID: ${recordIds[0]}`
        : "";

  return (
    <div
      className={`border min-w-[220px] max-w-[280px] rounded-xl px-3 py-2 text-xs flex-shrink-0 shadow-sm transition-all hover:shadow-md flex flex-col justify-between ${
        hasFeeConflict
          ? "bg-amber-50/90 border-amber-500"
          : "bg-[#ebf3f9] border-[#0066b3]"
      }`}
    >
      <div>
        {/* File Name Header with Index Badge */}
        <div className="flex items-center justify-between gap-1.5 font-bold text-[#0066b3] text-[11px]" title={fileName}>
          <div className="flex items-center gap-1.5 min-w-0 truncate">
            <span className="shrink-0 bg-[#0066b3] px-1.5 py-0.5 text-[9px] font-mono text-[#fff] rounded font-semibold">[{s.index || index}]</span>
            <FileText className="h-3.5 w-3.5 shrink-0 text-[#0066b3]" />
            <span className="truncate">{fileName}</span>
          </div>
          {trustLabel ? (
            <span className="shrink-0 rounded bg-white/80 px-1.5 py-0.5 text-[8px] font-semibold text-[#004f8a] border border-blue-200">
              {trustLabel}
            </span>
          ) : null}
        </div>

        {/* Conflict Notice Pill */}
        {hasFeeConflict ? (
          <div
            className="mt-1 inline-flex items-center gap-1 rounded bg-amber-100 px-1.5 py-0.5 text-[8.5px] font-semibold text-amber-900 border border-amber-300"
            title={feeConflictNote || "Legacy 2024-25 fee summary differs from official Fee_Structure.php tables"}
          >
            <AlertTriangle className="h-2.5 w-2.5 shrink-0 text-amber-700" />
            <span>Legacy 2024-25 · Fee Conflict</span>
          </div>
        ) : null}

        {/* Distinguishing Question or Record Titles */}
        {displayTitle ? (
          <p className="mt-1 text-[10px] text-[#222] line-clamp-2 font-medium leading-snug" title={fullTitleTooltip || displayTitle}>
            {displayTitle}
          </p>
        ) : null}

        {displaySection && displaySection !== displayTitle && (
          <p className="mt-0.5 flex items-center gap-1 truncate text-[9px] text-[#666]">
            <Folder className="h-2.5 w-2.5 shrink-0" />
            <span className="truncate">{displaySection}</span>
          </p>
        )}

        {metaSummary ? (
          <p className="mt-0.5 truncate text-[9px] text-[#555]" title={metaSummary}>
            {metaSummary}
          </p>
        ) : null}
      </div>

      {/* Verified URL when available, or Source File + Provenance Record ID(s) */}
      {verifiedUrl ? (
        <a
          href={verifiedUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="mt-1.5 flex items-center gap-1 truncate text-[10px] font-semibold text-[#c00] hover:text-[#900] hover:underline pt-1 border-t border-blue-100"
          title={verifiedUrl}
        >
          {isDoc ? <FileText className="h-2.5 w-2.5 shrink-0" /> : <ExternalLink className="h-2.5 w-2.5 shrink-0" />}
          <span className="truncate">{verifiedUrl.replace(/^https?:\/\//, "")}</span>
        </a>
      ) : (
        <div
          className="mt-1.5 truncate text-[9px] font-medium text-[#4a6278] pt-1 border-t border-blue-100"
          title={fullTitleTooltip || `${fileName} ${shortRecordIdLabel}`}
        >
          {shortRecordIdLabel ? `${fileName} · ${shortRecordIdLabel}` : `Source: ${fileName}`}
        </div>
      )}
    </div>
  );
}
