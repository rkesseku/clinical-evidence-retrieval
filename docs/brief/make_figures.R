# Build the brief's figures from docs/results/metrics.json.
# Run from the repository root:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RES <- file.path(dirname(dirname(HERE)), "docs", "results")
dir.create(FIG, showWarnings = FALSE)

m <- fromJSON(file.path(RES, "metrics.json"), simplifyVector = FALSE)

ORDER  <- c("bm25", "dense", "hybrid", "hybrid+rerank")
LABELS <- c(bm25 = "BM25", dense = "Dense", hybrid = "Hybrid (RRF)",
            `hybrid+rerank` = "Hybrid + re-rank")
COLS   <- c(bm25 = BRIEF_BASE, dense = BRIEF_PAL[["teal"]], hybrid = BRIEF_PAL[["navy"]],
            `hybrid+rerank` = BRIEF_PAL[["plum"]])
last_part <- function(s) sub(".*/", "", s)

# ---- Figure 1: architecture -------------------------------------------------
architecture <- function() {
  cfg <- m$config
  nodes <- data.frame(
    id = c("q", "bm25", "dense", "rrf", "rerank"),
    x  = c(0.775, 3.30, 3.30, 5.95, 8.60),
    y  = c(2.150, 3.175, 1.075, 2.125, 2.125),
    w  = c(1.45, 2.60, 2.60, 1.80, 2.70),
    h  = c(0.90, 1.05, 1.05, 1.05, 1.05),
    label = c("",
              sprintf("BM25 (inverted index)\nk1=%s, b=%s\ntop %s", cfg$bm25$k1, cfg$bm25$b, cfg$depth),
              sprintf("Dense bi-encoder\n%s\nexact cosine, top %s", last_part(cfg$encoder), cfg$depth),
              sprintf("Reciprocal rank\nfusion (k=%s)", cfg$rrf_k),
              sprintf("Cross-encoder re-rank\n%s\ntop %s candidates", last_part(cfg$reranker),
                      cfg$rerank_depth)),
    kind = c("main", "plain", "plain", "plain", "main")
  )
  edges <- data.frame(
    x    = c(1.50, 1.50, 4.60, 4.60, 6.85),
    y    = c(2.35, 1.95, 3.00, 1.25, 2.125),
    xend = c(2.00, 2.00, 5.05, 5.05, 7.25),
    yend = c(2.90, 1.35, 2.40, 1.85, 2.125)
  )
  notes <- data.frame(x = c(3.30, 3.30, 5.95, 8.60), y = c(3.88, 0.33, 1.42, 1.42),
                      label = c("bm25", "dense", "hybrid", "hybrid+rerank"))
  p <- diagram_brief(nodes, edges, notes, xlim = c(0, 10), ylim = c(0.08, 4.12), size = 2.85) +
    annotate("text", x = 0.775, y = 2.15, label = "Query\n(plain\nEnglish)", family = BRIEF_FONT,
             fontface = "bold", size = 2.95, lineheight = 0.95, colour = BRIEF_INK) +
    annotate("text", x = 8.60, y = 3.38, family = BRIEF_FONT, size = 2.75, colour = BRIEF_INK,
             lineheight = 1.05,
             label = paste("One scorer for every system:", "nDCG@10, Recall@100, MRR@10",
                           "+ paired bootstrap over queries", "Serving: FastAPI POST /search",
                           sep = "\n"))
  save_brief(p, file.path(FIG, "architecture.png"), width = 6.5, height = 2.63)
}

# ---- Figure 2: nDCG@10 by system and paired differences --------------------
ndcg_by_system <- function() {
  d <- data.frame(sys = factor(ORDER, levels = ORDER),
                  v = vapply(ORDER, function(k) m$systems[[k]][["ndcg@10"]], 0))
  ticks <- gsub(" \\(", "\n(", gsub(" \\+ ", " +\n", LABELS[ORDER]))
  a <- ggplot(d, aes(sys, v, fill = sys)) +
    geom_col(width = 0.65) +
    geom_text(aes(label = sprintf("%.3f", v)), vjust = -0.45, family = BRIEF_FONT, size = 2.8) +
    scale_fill_manual(values = COLS, guide = "none") +
    scale_x_discrete(labels = ticks) +
    scale_y_continuous(limits = c(0, 0.42), expand = c(0, 0)) +
    labs(x = NULL, y = "nDCG@10 (test)") +
    theme_brief(base_size = 9)

  rows <- list(c("bm25", "dense"), c("bm25", "hybrid"), c("bm25", "hybrid+rerank"),
               c("dense", "hybrid"), c("hybrid", "hybrid+rerank"))
  names <- c("Dense vs BM25", "Hybrid vs BM25", "Re-rank vs BM25", "Hybrid vs dense",
             "Re-rank vs hybrid")
  cmp <- do.call(rbind, lapply(seq_along(rows), function(i) {
    hit <- Filter(function(c) c$baseline == rows[[i]][1] && c$system == rows[[i]][2] &&
                    c$metric == "ndcg@10", m$comparisons)[[1]]
    data.frame(name = names[i], diff = hit$diff, lo = hit$ci_low, hi = hit$ci_high)
  }))
  cmp$name <- factor(cmp$name, levels = rev(names))
  cmp$grp <- ifelse(cmp$lo > 0, "up", ifelse(cmp$diff < 0, "down", "flat"))
  gcol <- c(up = BRIEF_PAL[["navy"]], down = BRIEF_PAL[["brick"]], flat = BRIEF_MUTE)
  b <- ggplot(cmp, aes(y = name, colour = grp)) +
    geom_vline(xintercept = 0, colour = "#777777", linewidth = 0.4, linetype = "22") +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.28, linewidth = 0.55, orientation = "y") +
    geom_point(aes(x = diff), size = 1.8) +
    geom_text(aes(x = hi + 0.003, label = sprintf("%+.3f", diff)), hjust = 0,
              family = BRIEF_FONT, size = 2.7) +
    scale_colour_manual(values = gcol, guide = "none") +
    scale_x_continuous(limits = c(-0.035, 0.075), breaks = seq(-0.025, 0.075, 0.025),
                       labels = function(x) sprintf("%+.3f", x)) +
    labs(x = "Paired difference in nDCG@10 (95% CI)", y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(axis.line.x = element_blank())
  save_brief_row(list(a, b), file.path(FIG, "ndcg_by_system.png"), width = 6.5, height = 2.45,
                 widths = c(1, 1.1))
}

# ---- Figure 3: latency ----------------------------------------------------------
latency_by_system <- function() {
  lat <- m$latency$systems
  d <- data.frame(sys = factor(ORDER, levels = rev(ORDER)),
                  med = vapply(ORDER, function(k) lat[[k]]$median_ms, 0),
                  p95 = vapply(ORDER, function(k) lat[[k]]$p95_ms, 0))
  d$txt <- ifelse(d$med < 10, sprintf("%.1f ms", d$med),
                  ifelse(d$med < 1000, paste(format(round(d$med), big.mark = ","), "ms"),
                         sprintf("%.1f s", d$med / 1000)))
  base <- 0.1   # left edge of the log axis, bars start here
  p <- ggplot(d, aes(y = sys)) +
    geom_rect(aes(xmin = base, xmax = med, ymin = as.numeric(sys) - 0.3,
                  ymax = as.numeric(sys) + 0.3, fill = sys)) +
    geom_point(aes(x = p95, shape = "p95"), colour = BRIEF_PAL[["brick"]], size = 4.2, stroke = 0.9) +
    geom_text(aes(x = p95 * 1.35, label = txt), hjust = 0, family = BRIEF_FONT, size = 2.8) +
    scale_fill_manual(values = COLS, guide = "none") +
    scale_shape_manual(values = c(p95 = "|"), labels = "95th percentile") +
    scale_y_discrete(labels = LABELS) +
    scale_x_log10(limits = c(base, 3e5), expand = c(0, 0),
                  breaks = 10^(-1:5), labels = c("0.1", "1", "10", "100", "1,000", "10,000", "100,000")) +
    labs(x = "Milliseconds per query on CPU (log scale), bars are medians", y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(axis.line.x = element_blank(), legend.position = "top",
          legend.box.spacing = unit(2, "pt"))
  save_brief(p, file.path(FIG, "latency_by_system.png"), width = 6.5, height = 1.95)
}

architecture()
ndcg_by_system()
latency_by_system()
