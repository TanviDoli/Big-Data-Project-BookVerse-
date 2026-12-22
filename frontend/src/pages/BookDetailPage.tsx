import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Bookmark, CheckCircle2, Info, Sparkles, Star } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { BookCover } from "../components/BookCover";
import { BookCard } from "../components/BookCard";
import { apiFetch } from "../lib/api";
import type { Book, LibraryStatus } from "../types";

interface DetailResponse {
  book: Book;
  user_state: { rating: number | null; library_status: LibraryStatus | null };
  explanation: {
    summary: string;
    reasons: string[];
    shared_genres: string[];
    note: string;
  } | null;
}

const STATUS_OPTIONS: { value: LibraryStatus; label: string }[] = [
  { value: "saved", label: "Saved" },
  { value: "want_to_read", label: "Want to read" },
  { value: "currently_reading", label: "Currently reading" },
  { value: "completed", label: "Completed" },
];

export function BookDetailPage() {
  const { bookId } = useParams();
  const [detail, setDetail] = useState<DetailResponse | null>(null);
  const [similar, setSimilar] = useState<Book[]>([]);
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!bookId) return;
    setLoading(true);
    setError("");
    Promise.all([
      apiFetch<DetailResponse>(`/api/books/${encodeURIComponent(bookId)}`),
      apiFetch<{ items: Book[] }>(`/api/books/${encodeURIComponent(bookId)}/similar?limit=6`),
    ])
      .then(([d, s]) => {
        setDetail(d);
        setSimilar(s.items || []);
      })
      .catch((e) => setError(e?.message || "Book not found."))
      .finally(() => setLoading(false));
  }, [bookId]);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(""), 3000);
  };

  const handleRate = async (rating: number) => {
    if (!detail) return;
    try {
      const res = await apiFetch("/api/ratings", {
        method: "POST",
        body: JSON.stringify({ book_id: detail.book.book_id, rating }),
      });
      setDetail((prev) =>
        prev
          ? {
              ...prev,
              book: {
                ...prev.book,
                website_avg_rating: res.website_avg_rating,
                website_ratings_count: res.website_ratings_count,
              },
              user_state: { ...prev.user_state, rating },
            }
          : prev
      );
      showToast(
        res.factor_source === "folded_in"
          ? `Rated ${rating}/5 — taste profile upgraded with collaborative fold-in!`
          : `Rated ${rating}/5 — recommendations updated.`
      );
    } catch (e: any) {
      showToast(e?.message || "Please log in to rate books.");
    }
  };

  const handleStatus = async (status: LibraryStatus) => {
    if (!detail) return;
    try {
      await apiFetch("/api/library", {
        method: "POST",
        body: JSON.stringify({ book_id: detail.book.book_id, status }),
      });
      setDetail((prev) =>
        prev ? { ...prev, user_state: { ...prev.user_state, library_status: status } } : prev
      );
      showToast(`Shelf status updated to ${status.replace(/_/g, " ")}.`);
    } catch (e: any) {
      showToast(e?.message || "Could not update library.");
    }
  };

  const book = detail?.book;
  const isNew = book?.catalogue_type === "new";

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />
      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
        <Link
          to="/home"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-bv-muted transition hover:text-bv-text"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to recommendations
        </Link>

        {toast && (
          <div className="fixed bottom-6 right-6 z-50 flex items-center gap-2 rounded-2xl border border-bv-primary/40 bg-bv-surface px-4 py-3 text-sm font-medium shadow-card">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            {toast}
          </div>
        )}

        {loading ? (
          <div className="mt-8 h-80 animate-pulse rounded-3xl bg-bv-surface" />
        ) : error || !book ? (
          <div className="mt-8 rounded-3xl border border-bv-border bg-bv-surface p-12 text-center">
            <p className="font-display text-lg font-bold">{error || "Book not found"}</p>
          </div>
        ) : (
          <>
            <div className="glass-panel mt-6 grid gap-8 rounded-3xl p-6 sm:p-8 md:grid-cols-12 shadow-card">
              <div className="md:col-span-4 lg:col-span-3">
                <div className="overflow-hidden rounded-2xl border border-bv-border shadow-card">
                  <BookCover
                    src={book.cover_url}
                    title={book.title}
                    author={book.authors?.[0]}
                    className="aspect-[2/3] w-full"
                  />
                </div>
              </div>

              <div className="flex flex-col md:col-span-8 lg:col-span-9">
                <div className="flex flex-wrap items-center gap-2">
                  {isNew ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-bv-primary/20 px-3 py-1 text-xs font-semibold text-bv-accent">
                      <Sparkles className="h-3.5 w-3.5" />
                      New to model
                    </span>
                  ) : (
                    <span className="rounded-full bg-bv-elevated px-3 py-1 text-xs font-semibold text-bv-muted">
                      Established catalogue
                    </span>
                  )}
                  {book.publication_year && (
                    <span className="text-xs text-bv-muted">{book.publication_year}</span>
                  )}
                  {book.num_pages && (
                    <span className="text-xs text-bv-muted">• {book.num_pages} pages</span>
                  )}
                </div>

                <h1 className="mt-3 font-display text-3xl font-extrabold leading-tight sm:text-4xl">
                  {book.title}
                </h1>
                <p className="mt-1.5 text-base font-medium text-bv-muted">
                  by {book.authors?.length ? book.authors.join(", ") : "Unknown Author"}
                </p>

                {/* Genre pills */}
                <div className="mt-4 flex flex-wrap gap-2">
                  {(book.genres || []).slice(0, 6).map((g) => (
                    <span
                      key={g}
                      className="rounded-xl border border-bv-border bg-bv-elevated px-3 py-1 text-xs font-medium text-bv-text"
                    >
                      {g}
                    </span>
                  ))}
                </div>

                {/* Ratings bar (never exposes withheld historical rating on new books!) */}
                <div className="mt-6 flex flex-wrap gap-6 rounded-2xl border border-bv-border bg-bv-elevated/60 p-4">
                  {!isNew && typeof book.historical_avg_rating === "number" && (
                    <div>
                      <p className="text-[11px] font-semibold uppercase tracking-wide text-bv-muted">
                        Historical Goodreads
                      </p>
                      <p className="mt-1 inline-flex items-center gap-1.5 text-lg font-bold text-amber-400">
                        <Star className="h-4.5 w-4.5 fill-amber-400" />
                        {book.historical_avg_rating.toFixed(2)}
                        <span className="text-xs font-normal text-bv-muted">
                          ({(book.historical_ratings_count || 0).toLocaleString()} ratings)
                        </span>
                      </p>
                    </div>
                  )}

                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-bv-muted">
                      BookVerse Community
                    </p>
                    <p className="mt-1 text-sm font-semibold text-bv-text">
                      {book.website_ratings_count && typeof book.website_avg_rating === "number"
                        ? `${book.website_avg_rating.toFixed(1)} / 5 (${book.website_ratings_count} rating${
                            book.website_ratings_count === 1 ? "" : "s"
                          })`
                        : "Not rated on BookVerse yet"}
                    </p>
                  </div>

                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wide text-bv-muted">
                      Your Rating
                    </p>
                    <div className="mt-1 flex items-center gap-1">
                      {[1, 2, 3, 4, 5].map((star) => (
                        <button
                          key={star}
                          type="button"
                          onClick={() => handleRate(star)}
                          aria-label={`Rate ${star} stars`}
                        >
                          <Star
                            className={`h-5 w-5 transition ${
                              (detail.user_state.rating || 0) >= star
                                ? "fill-amber-400 text-amber-400"
                                : "text-bv-muted/40 hover:text-amber-400"
                            }`}
                          />
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Reading shelf controls */}
                <div className="mt-5 flex flex-wrap items-center gap-2">
                  <Bookmark className="h-4 w-4 text-bv-accent" />
                  {STATUS_OPTIONS.map((opt) => {
                    const active = detail.user_state.library_status === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => handleStatus(opt.value)}
                        className={`rounded-xl border px-3.5 py-1.5 text-xs font-semibold transition ${
                          active
                            ? "border-bv-primary bg-bv-primary text-white shadow-glow"
                            : "border-bv-border bg-bv-surface text-bv-muted hover:text-bv-text"
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>

                {/* Description */}
                <div className="mt-6">
                  <h2 className="font-display text-sm font-bold uppercase tracking-wider text-bv-muted">
                    About this book
                  </h2>
                  <p className="mt-2 whitespace-pre-line text-sm leading-relaxed text-bv-text/90">
                    {book.description || "No description provided for this edition."}
                  </p>
                </div>

                {/* Publication details */}
                <div className="mt-6 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                  {[
                    ["Publisher", book.publisher],
                    ["Language", book.language_code?.toUpperCase()],
                    ["ISBN", book.isbn13 || book.isbn],
                    ["Format", book.format],
                  ]
                    .filter(([, v]) => v)
                    .map(([label, val]) => (
                      <div key={label as string} className="rounded-xl border border-bv-border bg-bv-elevated/50 p-3">
                        <p className="text-[11px] text-bv-muted">{label}</p>
                        <p className="mt-0.5 font-semibold text-bv-text">{val}</p>
                      </div>
                    ))}
                </div>
              </div>
            </div>

            {/* Grounded Recommendation Explanation */}
            {detail.explanation && (
              <section className="mt-6 rounded-3xl border border-bv-primary/25 bg-bv-primary/5 p-6">
                <div className="flex items-start gap-3">
                  <Info className="mt-0.5 h-5 w-5 shrink-0 text-bv-accent" />
                  <div>
                    <h2 className="font-display text-base font-bold">Why this book may match you</h2>
                    <ul className="mt-2 space-y-1 text-sm text-bv-text/90">
                      {detail.explanation.reasons.map((r, i) => (
                        <li key={i}>• {r}</li>
                      ))}
                    </ul>
                    <p className="mt-2 text-xs text-bv-muted">{detail.explanation.note}</p>
                  </div>
                </div>
              </section>
            )}

            {/* Similar Books */}
            {similar.length > 0 && (
              <section className="mt-10">
                <h2 className="font-display text-xl font-extrabold">Similar books</h2>
                <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-6">
                  {similar.map((b) => (
                    <BookCard key={b.book_id} book={b} />
                  ))}
                </div>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
