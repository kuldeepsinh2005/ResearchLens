export const VENUE_TYPES = [
  "JOURNAL",
  "CONFERENCE",
  "BOOK_CHAPTER",
  "PATENT",
  "OTHER",
];

export const VENUE_TYPE_OPTIONS = ["", ...VENUE_TYPES];

export const EMPTY_PAGE = { count: 0, results: [], next: null, previous: null };

export function normalizePage(res) {
  return {
    count: typeof res?.count === "number" ? res.count : 0,
    results: Array.isArray(res?.results) ? res.results : [],
    next: res?.next || null,
    previous: res?.previous || null,
  };
}

export function isInvalidPageError(err) {
  if (!err || err.status !== 404) return false;
  const detail =
    typeof err.data?.detail === "string"
      ? err.data.detail
      : typeof err.message === "string"
      ? err.message
      : "";
  return /^invalid page\.?$/i.test(detail.trim());
}
