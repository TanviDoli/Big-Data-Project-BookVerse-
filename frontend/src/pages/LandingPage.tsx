import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, BookOpen, Compass, Sparkles } from "lucide-react";
import { Navbar } from "../components/Navbar";
import { BookCover } from "../components/BookCover";
import { apiFetch } from "../lib/api";

interface ShowcaseBook {
  book_id: string;
  title: string;
  authors: string[];
  cover_url?: string;
}

export function LandingPage() {
  const [showcase, setShowcase] = useState<ShowcaseBook[]>([]);

  useEffect(() => {
    apiFetch<{ books: ShowcaseBook[] }>("/api/books/showcase?limit=12")
      .then((res) => setShowcase(res.books || []))
      .catch(() => setShowcase([]));
  }, []);

  return (
    <div className="min-h-screen bg-bv-bg text-bv-text">
      <Navbar />

      <main className="relative overflow-hidden">
        {/* Ambient gradient orbs */}
        <div className="hero-orb pointer-events-none absolute -top-24 left-1/4 h-96 w-96 rounded-full" />
        <div className="hero-orb pointer-events-none absolute right-0 top-48 h-80 w-80 rounded-full opacity-70" />

        <section className="mx-auto grid max-w-7xl items-center gap-12 px-4 py-16 sm:px-6 lg:grid-cols-12 lg:gap-10 lg:px-8 lg:py-24">
          {/* Left Hero Copy */}
          <div className="relative z-10 lg:col-span-6">
            <span className="inline-flex items-center gap-2 rounded-full border border-bv-primary/30 bg-bv-primary/10 px-3.5 py-1 text-xs font-semibold text-bv-accent">
              <Sparkles className="h-3.5 w-3.5" />
              Personalized Discovery for Readers
            </span>

            <h1 className="mt-6 font-display text-4xl font-extrabold leading-[1.08] tracking-tight sm:text-5xl lg:text-[3.4rem]">
              Your next favourite book hasn&apos;t been{" "}
              <span className="bg-gradient-to-r from-bv-primary to-bv-accent bg-clip-text text-transparent">
                discovered yet.
              </span>
            </h1>

            <p className="mt-6 max-w-xl text-base leading-relaxed text-bv-muted sm:text-lg">
              Most book platforms only suggest popular titles everyone has already read. BookVerse
              learns your unique taste and surfaces <strong className="text-bv-text">newly added books</strong>{" "}
              that are fresh to the recommendation model — right from your very first visit.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link
                to="/signup"
                className="inline-flex items-center gap-2 rounded-2xl bg-gradient-to-r from-bv-primary to-bv-accent px-7 py-3.5 text-sm font-bold text-white shadow-glow transition hover:scale-[1.02] hover:opacity-95"
              >
                Find my next read
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/login"
                className="inline-flex items-center gap-2 rounded-2xl border border-bv-border bg-bv-surface px-6 py-3.5 text-sm font-semibold text-bv-text transition hover:border-bv-primary/50"
              >
                I already have an account
              </Link>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-4 sm:grid-cols-3">
              {[
                { icon: Sparkles, title: "Fresh Picks First", desc: "Unexplored titles tailored to your reading profile." },
                { icon: Compass, title: "Explore Classics", desc: "Switch anytime to beloved community-rated books." },
                { icon: BookOpen, title: "Personal Shelf", desc: "Track reading status, ratings, and taste evolution." },
              ].map(({ icon: Icon, title, desc }) => (
                <div key={title} className="glass-panel rounded-2xl p-4">
                  <Icon className="h-5 w-5 text-bv-accent" />
                  <h3 className="mt-2.5 font-display text-sm font-bold">{title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-bv-muted">{desc}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Right Real Cover Showcase */}
          <div className="relative z-10 lg:col-span-6">
            <div className="glass-panel rounded-3xl p-4 sm:p-5 shadow-card">
              <div className="grid grid-cols-3 gap-3 sm:grid-cols-4">
                {(showcase.length > 0 ? showcase.slice(0, 12) : Array.from({ length: 8 })).map((item, idx) => {
                  const book = item as ShowcaseBook | undefined;
                  return (
                    <div
                      key={book?.book_id || idx}
                      className={`overflow-hidden rounded-xl border border-bv-border bg-bv-elevated shadow transition duration-500 hover:-translate-y-1 ${
                        idx % 2 === 1 ? "sm:translate-y-2" : ""
                      }`}
                    >
                      <div className="aspect-[2/3] w-full">
                        {book?.book_id ? (
                          <BookCover
                            src={book.cover_url}
                            title={book.title}
                            author={book.authors?.[0]}
                            className="h-full w-full"
                          />
                        ) : (
                          <div className="book-cover-fallback h-full w-full animate-pulse opacity-60" />
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-bv-border py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-3 px-4 text-xs text-bv-muted sm:flex-row sm:px-6 lg:px-8">
          <span>BookVerse — Personalized Book Discovery Platform</span>
          <span>Powered by hybrid latent-factor &amp; semantic representation learning</span>
        </div>
      </footer>
    </div>
  );
}
