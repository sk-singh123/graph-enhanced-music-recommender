import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Sonora — find your next favourite song",
  description: "Explainable music recommendations from trained models, co-listening and a song graph.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">
        <header className="mx-auto flex max-w-5xl items-center justify-between px-5 py-5">
          <a href="/" className="text-sm font-bold tracking-[0.2em] text-ink">SONORA</a>
          <nav className="flex gap-5 text-sm text-muted">
            <a href="/" className="hover:text-ink">Discover</a>
            <a href="/ask" className="hover:text-ink">Describe a playlist</a>
            <a href="/about" className="hover:text-ink">How it works</a>
          </nav>
        </header>
        <main className="mx-auto max-w-5xl px-5 pb-16">{children}</main>
        <footer className="mx-auto max-w-5xl px-5 pb-8 text-xs text-muted">
          Concept project. Data: Million Song Dataset + Spotify + Last.fm (Kaggle). Spotify links open the original service; this is not an official Spotify product.
        </footer>
      </body>
    </html>
  );
}
