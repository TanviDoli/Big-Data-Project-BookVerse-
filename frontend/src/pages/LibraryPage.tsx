import React, { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { BookMarked, Star, Trash2 } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { BookCover } from "../components/BookCover";
import { apiFetch } from "../lib/api";
import type { Book, LibraryStatus } from "../types";

interface LibraryEntry {
  book_id: string;
  status: LibraryStatus;
  user_rating: number | null;
  updated_at: string;
  book: Book;
}

const TABS: { key: string; label: string }[] = [
  { key: "all", label: "All" },
  { key: "saved", label: "Saved" },
  { key: "want_to_read", label: "Want to read" },
  { key: "currently_reading", label: "Reading" },
  { key: "completed", label: "Completed" },
];

export function LibraryPage() {
  const [tab, setTab] = useState("all");
  const [items, setItems] = useState<LibraryEntry[]>([]);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ items: LibraryEntry[]; counts: Record<string, number> }>(
        `/api/library?status=${tab}`
      );
      setItems(res.items || []);
      setCounts(res.counts || {});
    } finally {
      setLoading(false);
    }
  }, [tab]);

  useEffect(() => {
    load();
  }, [load]);

  const updateStatus = async (bookId: string, status: LibraryStatus) => {
    await apiFetch("/api/library", {
      method: "POST",
      body: JSON.stringify({ book_id: bookId, status }),
    });
    load();
  };

  const remove = async (bookId: string) => {
    await apiFetch(`/api/library/${encodeURIComponent(bookId)}`, { method: "DELETE" });
    load();
  };

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <BookMarked className="h-6 w-6 text-bv-accent" />
          <h1 className="font-display text-3xl font-extrabold">My Library</h1>
        </div>
        <p className="mt-1 text-sm text-bv-muted">Your private reading shelf, persisted securely in MongoDB.</p>

        {/* Filter tabs */}
        <div className="mt-6 flex flex-wrap gap-2">
          {TABS.map((t) => {
            const active = tab === t.key;
            return (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-sm font-semibold transition ${
                  active
                    ? "border-bv-primary bg-bv-primary text-white shadow-glow"
                    : "border-bv-border bg-bv-surface text-bv-muted hover:text-bv-text"
                }`}
              >
                {t.label}
                <span className={`rounded-full px-1.5 py-0.5 text-[11px] ${active ? "bg-white/20" : "bg-bv-elevated"}`}>
                  {counts[t.key] || 0}
                </span>
              </button>
            );
          })}
        </div>

        {loading ? (
          <div className="mt-8 grid gap-4 sm:grid-cols-2">
            {Array.from({ length: 4 }).map((_, i) => (
              <div key={i} className="h-32 animate-pulse rounded-2xl bg-bv-surface" />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="mt-10 rounded-3xl border border-bv-border bg-bv-surface p-12 text-center">
            <p className="font-display text-lg font-bold">This shelf is empty</p>
            <p className="mt-1 text-sm text-bv-muted">Save books from your recommendations to track them here.</p>
            <Link
              to="/home"
              className="mt-4 inline-flex rounded-xl bg-bv-primary px-5 py-2.5 text-sm font-semibold text-white"
            >
              Browse recommendations
            </Link>
          </div>
        ) : (
          <div className="mt-6 grid gap-4 sm:grid-cols-2">
            {items.map((entry) => (
              <div
                key={entry.book_id}
                className="flex gap-4 rounded-2xl border border-bv-border bg-bv-surface p-4 shadow-card"
              >
                <Link to={`/books/${encodeURIComponent(entry.book_id)}`} className="shrink-0">
                  <BookCover
                    src={entry.book.cover_url}
                    title={entry.book.title}
                    author={entry.book.authors?.[0]}
                    className="h-28 w-20 rounded-xl"
                  />
                </Link>
                <div className="flex min-w-0 flex-1 flex-col">
                  <Link
                    to={`/books/${encodeURIComponent(entry.book_id)}`}
                    className="line-clamp-2 font-display text-sm font-bold hover:text-bv-accent"
                  >
                    {entry.book.title}
                  </Link>
                  <p className="mt-0.5 line-clamp-1 text-xs text-bv-muted">
                    {entry.book.authors?.[0] || "Unknown Author"}
                  </p>
                  {entry.user_rating && (
                    <span className="mt-1 inline-flex items-center gap-1 text-xs font-semibold text-amber-400">
                      <Star className="h-3.5 w-3.5 fill-amber-400" /> Your rating: {entry.user_rating}/5
                    </span>
                  )}

                  <div className="mt-auto flex items-center justify-between gap-2 pt-3">
                    <select
                      value={entry.status}
                      onChange={(e) => updateStatus(entry.book_id, e.target.value as LibraryStatus)}
                      aria-label="Update reading status"
                      className="rounded-lg border border-bv-border bg-bv-elevated px-2.5 py-1 text-xs font-medium outline-none"
                    >
                      <option value="saved">Saved</option>
                      <option value="want_to_read">Want to read</option>
                      <option value="currently_reading">Currently reading</option>
                      <option value="completed">Completed</option>
                    </select>
                    <button
                      type="button"
                      onClick={() => remove(entry.book_id)}
                      aria-label="Remove from library"
                      className="rounded-lg p-1.5 text-bv-muted transition hover:bg-rose-500/10 hover:text-rose-400"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
