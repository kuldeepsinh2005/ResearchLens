import { useState } from "react";
import { publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";

export default function CorrectAuthorPositionPanel({
  publicationId,
  association,
  onSuccess,
  onCancel,
}) {
  const slots = Array.isArray(association?.author_slots) && association.author_slots.length > 0
    ? association.author_slots
    : (association?.publication?.authors || []).map((a) => ({
        author_position: a.author_position,
        author_name: a.author_name,
        is_occupied: a.author_position === association?.author_position,
        is_self: a.author_position === association?.author_position,
      }));

  const [selectedPosition, setSelectedPosition] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const currentPos = association?.author_position;

  const handleRequestSubmit = (e) => {
    e.preventDefault();
    setError("");
    if (!selectedPosition) {
      setError("Select an unclaimed author position first.");
      return;
    }
    setConfirming(true);
  };

  const handleConfirm = async () => {
    setSubmitting(true);
    setError("");
    try {
      const updated = await publicationsApi.correctAuthorPosition(publicationId, {
        author_position: Number(selectedPosition),
      });
      setConfirming(false);
      if (onSuccess) await onSuccess(updated);
    } catch (err) {
      setError(err.message || "Failed to update author position.");
      setConfirming(false);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form
      onSubmit={handleRequestSubmit}
      className="border-t border-slate-200 pt-3 mt-3 space-y-3 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="font-semibold text-slate-900">Correct Author Position</h4>
          <p className="text-slate-600">
            Current position: <strong>#{currentPos}</strong> ({association?.author_name}). Select an
            unclaimed author position to move your association.
          </p>
        </div>
      </div>

      <AlertBanner message={error} onDismiss={() => setError("")} />

      <div className="space-y-1.5">
        {slots.map((slot) => {
          const isCurrent = slot.is_self || slot.author_position === currentPos;
          const isOccupiedOther = Boolean(slot.is_occupied) && !isCurrent;
          const isSelectable = !isCurrent && !isOccupiedOther;

          return (
            <label
              key={slot.author_position}
              className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 ${
                isCurrent
                  ? "border-indigo-200 bg-indigo-50 text-indigo-900"
                  : isOccupiedOther
                  ? "border-slate-200 bg-slate-100 text-slate-500 cursor-not-allowed"
                  : "border-slate-200 bg-white hover:bg-slate-50 cursor-pointer"
              }`}
            >
              <span className="flex items-center gap-2">
                <input
                  type="radio"
                  name={`correct-pos-${publicationId}`}
                  value={slot.author_position}
                  disabled={!isSelectable || submitting}
                  checked={String(selectedPosition) === String(slot.author_position)}
                  onChange={(e) => {
                    setSelectedPosition(e.target.value);
                    setConfirming(false);
                    setError("");
                  }}
                />
                <span className="font-medium">
                  #{slot.author_position}. {slot.author_name}
                </span>
              </span>
              <span className="shrink-0">
                {isCurrent ? (
                  <span className="px-2 py-0.5 rounded bg-indigo-100 text-indigo-800 font-medium">
                    Current position
                  </span>
                ) : isOccupiedOther ? (
                  <span className="px-2 py-0.5 rounded bg-amber-100 text-amber-800 font-medium">
                    Occupied — administrator resolution required
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 font-medium">
                    Unclaimed
                  </span>
                )}
              </span>
            </label>
          );
        })}
      </div>

      {confirming ? (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-amber-900">
            Confirm moving your association from position <strong>#{currentPos}</strong> to position{" "}
            <strong>#{selectedPosition}</strong>? Your approval and removal state will be preserved.
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={() => setConfirming(false)}
              className="px-3 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={handleConfirm}
              className="px-3 py-1.5 rounded bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50"
            >
              {submitting ? "Updating..." : "Confirm Move"}
            </button>
          </div>
        </div>
      ) : (
        <div className="flex justify-end gap-2">
          {onCancel && (
            <button
              type="button"
              disabled={submitting}
              onClick={onCancel}
              className="px-3 py-1.5 rounded-lg border border-slate-300 text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
          )}
          <button
            type="submit"
            disabled={submitting || !selectedPosition}
            className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50"
          >
            Update Position
          </button>
        </div>
      )}
    </form>
  );
}
