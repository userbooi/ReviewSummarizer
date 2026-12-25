// Title artwork: star-rated reviews flow along strands into one seal, stamped with a V-shaped check.

const REVIEWS = [
  { x: 26, y: 4, stars: 3 },
  { x: 2, y: 43, stars: 5 },
  { x: 38, y: 82, stars: 4 },
  { x: 2, y: 121, stars: 2 },
  { x: 26, y: 160, stars: 5 },
];
const SEAL = { x: 570, y: 100 };
const STRANDS_PER_REVIEW = 4;
const SCALLOPS = 20;

function strandPath(review: number, strand: number) {
  const { x, y } = REVIEWS[review];
  const startX = x + 78;
  const startY = y + 15 + (strand - 1.5) * 5.5;
  // alternate strands cross over before they reach the seal, which gives the woven look
  const spread = (review * STRANDS_PER_REVIEW + strand - 9.5) * 1.5 * (strand % 2 ? -1 : 1);
  const endY = SEAL.y + spread;
  return `M${startX} ${startY}C${startX + 180} ${startY} ${290 + strand * 16} ${endY} 505 ${endY}`;
}

function starPath(x: number, y: number) {
  const points = Array.from({ length: 10 }, (_, i) => {
    const radius = i % 2 === 0 ? 5 : 2.2;
    const angle = -Math.PI / 2 + (i * Math.PI) / 5;
    return `${(x + radius * Math.cos(angle)).toFixed(1)} ${(y + radius * Math.sin(angle)).toFixed(1)}`;
  });
  return `M${points.join("L")}Z`;
}

function sealPath() {
  const points = Array.from({ length: SCALLOPS + 1 }, (_, i) => {
    const angle = (2 * Math.PI * i) / SCALLOPS;
    return `${(SEAL.x + 68 * Math.cos(angle)).toFixed(1)} ${(SEAL.y + 68 * Math.sin(angle)).toFixed(1)}`;
  });
  return `M${points[0]}${points.slice(1).map((p) => `A11.5 11.5 0 0 1 ${p}`).join("")}Z`;
}

const STRANDS = REVIEWS.flatMap((_, review) =>
  Array.from({ length: STRANDS_PER_REVIEW }, (_, strand) => strandPath(review, strand)),
);
const PULSES = REVIEWS.map((_, review) => strandPath(review, review % STRANDS_PER_REVIEW));
const SEAL_PATH = sealPath();

export default function VerdictArt({ className }: { className?: string }) {
  return (
    <svg
      role="img"
      aria-label="Star-rated reviews flowing together into one official seal marked with a V-shaped check"
      viewBox="0 0 670 200"
      fill="none"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <defs>
        <linearGradient id="verdict-flow" gradientUnits="userSpaceOnUse" x1="80" y1="0" x2="495" y2="0">
          <stop offset="0" stopColor="#3f7f8d" />
          <stop offset="1" stopColor="var(--color-lime)" />
        </linearGradient>
      </defs>

      <g stroke="url(#verdict-flow)" strokeWidth={1.75}>
        {STRANDS.map((d) => (
          <path key={d} d={d} />
        ))}
      </g>
      <g stroke="#f4ffd0" strokeWidth={3.5} strokeDasharray="16 600" strokeDashoffset={-230}>
        {PULSES.map((d, i) => (
          <path
            key={d}
            d={d}
            className="animate-pulse-along motion-reduce:animate-none"
            style={{ animationDelay: `${-i * 0.7}s` }}
          />
        ))}
      </g>

      {REVIEWS.map(({ x, y, stars }) => (
        <g key={`${x}-${y}`}>
          <path
            d={`M${x + 9} ${y}h60a9 9 0 0 1 9 9v12a9 9 0 0 1-9 9H${x + 24}l-8 7v-7h-7a9 9 0 0 1-9-9v-12a9 9 0 0 1 9-9z`}
            fill="#072a32"
            stroke="#5e98a4"
            strokeWidth={1.5}
          />
          {[0, 1, 2, 3, 4].map((i) => (
            <path key={i} d={starPath(x + 13 + 13 * i, y + 15)} className={i < stars ? "fill-lime" : "fill-[#3f7480]"} />
          ))}
        </g>
      ))}

      <g className="stroke-lime">
        <circle cx={SEAL.x} cy={SEAL.y} r={98} strokeOpacity={0.28} strokeWidth={1.5} />
        <circle
          cx={SEAL.x}
          cy={SEAL.y}
          r={89}
          strokeOpacity={0.75}
          strokeWidth={2.5}
          strokeDasharray="1 8.32"
          className="animate-orbit motion-reduce:animate-none"
          style={{ transformOrigin: `${SEAL.x}px ${SEAL.y}px` }}
        />
        <path d={SEAL_PATH} stroke="none" className="fill-lime" />
        <circle cx={SEAL.x} cy={SEAL.y} r={58} stroke="none" className="fill-petrol" />
        <circle cx={SEAL.x} cy={SEAL.y} r={51} strokeOpacity={0.55} strokeWidth={1.5} />
        <path
          d={`M${SEAL.x - 27} ${SEAL.y - 10}L${SEAL.x - 7} ${SEAL.y + 25}L${SEAL.x + 30} ${SEAL.y - 28}`}
          strokeWidth={14}
        />
      </g>
    </svg>
  );
}
