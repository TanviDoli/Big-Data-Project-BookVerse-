import React from "react";
import { Link } from "react-router-dom";
import { Bookmark, BookmarkCheck, Sparkles, Star } from "lucide-react";
import type { Book } from "../types";
import { BookCover } from "./BookCover";

interface Props {
  book: Book;
  onToggleSave?: (book: Book) => void;
  saving?: boolean;
}

export function BookCard({ book, onToggleSave, saving }: Props) {
  const isSaved = Boolean(book.library_status);
  const primaryAuthor = book.authors?.[0] || "Unknown Author";
  const primaryGenre = book.genres?.[0];
  const isNew = book.catalogue_type === "new";

  return (
    <article className="group relative flex flex-col overflow-hidden rounded-2xl border border-bv-border bg-bv-surface transition-all duration-300 hover:-translate-y-1 hover:border-bv-primary/50 hover:shadow-card">
      <Link to={`/books/${encodeURIComponent(book.book_id)}`} className="relative block aspect-[2/3] w-full overflow-hidden bg-bv-elevated">
        <BookCover
          src={book.cover_url}
          title={book.title}
          author={primaryAuthor}
          className="h-full w-full transition-transform duration-500 group-hover:scale-[1.04]"
        />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-black/70 via-black/20 to-transparent" />

        {/* Status badge */}
        <div className="absolute left-2.5 top-2.5 flex flex-wrap gap-1.5">
          {isNew && (
            <span className="inline-flex items-center gap-1 rounded-full bg-bv-primary/90 px-2.5 py-0.5 text-[11px] font-semibold text-white shadow backdrop-blur-sm">
              <Sparkles className="h-3 w-3" />
              New
            </span>
          )}
        </div>

        {/* Relative match score (monotonic scaling of ALS dot product) */}
        {typeof book.relative_match === "number" && (
          <div
            title="Relative latent-space match within this catalogue (not a probability)"
            className="absolute bottom-2.5 left-2.5 rounded-full bg-black/70 px-2.5 py-0.5 text-[11px] font-semibold text-purple-200 backdrop-blur-md"
          >
            {Math.round(book.relative_match)}% match
          </div>
        )}
      </Link>

      {/* Save icon */}
      {onToggleSave && (
        <button
          type="button"
          onClick={(e) => {
            e.preventDefault();
            onToggleSave(book);
          }}
          disabled={saving}
          aria-label={isSaved ? "Saved in library" : "Save to library"}
          className={`absolute right-2.5 top-2.5 flex h-8 w-8 items-center justify-center rounded-full backdrop-blur-md transition ${
            isSaved
              ? "bg-bv-primary text-white shadow-glow"
              : "bg-black/50 text-white/90 hover:bg-bv-primary hover:text-white"
          }`}
        >
          {isSaved ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
        </button>
      )}

      <div className="flex flex-1 flex-col p-3.5">
        <Link to={`/books/${encodeURIComponent(book.book_id)}`} className="hover:text-bv-accent transition">
          <h3 className="line-clamp-2 font-display text-sm font-bold leading-snug text-bv-text">
            {book.title}
          </h3>
        </Link>
        <p className="mt-1 line-clamp-1 text-xs text-bv-muted">{primaryAuthor}</p>

        <div className="mt-auto flex items-center justify-between gap-2 pt-3">
          {primaryGenre ? (
            <span className="line-clamp-1 rounded-md bg-bv-elevated px-2 py-0.5 text-[11px] font-medium text-bv-muted">
              {primaryGenre.split(",")[0]}
            </span>
          ) : (
            <span />
          )}

          {/* ONLY display historical rating on existing warm books — NEVER fake stars on new books! */}
          {!isNew && typeof book.historical_avg_rating === "number" ? (
            <span className="inline-flex shrink-0 items-center gap-1 text-xs font-semibold text-amber-400">
              <Star className="h-3.5 w-3.5 fill-amber-400" />
              {book.historical_avg_rating.toFixed(2)}
            </span>
          ) : typeof book.website_avg_rating === "number" && (book.website_ratings_count || 0) > 0 ? (
            <span className="inline-flex shrink-0 items-center gap-1 text-xs font-semibold text-amber-400">
              <Star className="h-3.5 w-3.5 fill-amber-400" />
              {book.website_avg_rating.toFixed(1)}
            </span>
          ) : null}
        </div>
      </div>
    </article>
  );
}
