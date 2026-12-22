import React, { useState } from "react";
import { BookOpen } from "lucide-react";

interface Props {
  src?: string;
  title: string;
  author?: string;
  className?: string;
}

export function BookCover({ src, title, author, className = "" }: Props) {
  const [failed, setFailed] = useState(false);
  const showImage = Boolean(src && src.startsWith("http") && !src.toLowerCase().includes("nophoto") && !failed);

  if (!showImage) {
    return (
      <div
        className={`book-cover-fallback flex flex-col justify-between p-3 text-left select-none ${className}`}
      >
        <div className="flex items-center justify-between opacity-70">
          <BookOpen className="h-4 w-4 text-bv-accent" />
          <span className="h-1.5 w-8 rounded-full bg-bv-accent/50" />
        </div>
        <div>
          <p className="line-clamp-3 font-display text-xs font-bold leading-snug text-white dark:text-white">
            {title}
          </p>
          {author && (
            <p className="mt-1 line-clamp-1 text-[10px] font-medium text-white/75">{author}</p>
          )}
        </div>
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={title}
      loading="lazy"
      onError={() => setFailed(true)}
      className={`object-cover ${className}`}
    />
  );
}
