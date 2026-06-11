import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Neural Parallel Universe Simulator",
  description: "Generate alternative historical timelines using AI causal reasoning",
  openGraph: {
    title: "Neural Parallel Universe Simulator",
    description: "Ask 'what if' questions about history. Get AI-generated alternative timelines.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="scroll-smooth">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="font-body bg-void text-star antialiased min-h-screen">
        {children}
      </body>
    </html>
  );
}
