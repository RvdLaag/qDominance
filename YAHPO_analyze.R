# Original script of  Pfisterer et al., edited to save pareto fronts and ranks to file.
# Pfisterer, F., Schneider, L., Moosbauer, J., Binder, M. &amp; Bischl, B.. (2022). YAHPO Gym - An Efficient Multi-Objective Multi-Fidelity Benchmark for Hyperparameter Optimization. <i>Proceedings of the First International Conference on Automated Machine Learning</i>, in <i>Proceedings of Machine Learning Research</i> 188:3/1-39 Available from https://proceedings.mlr.press/v188/pfisterer22a.html.


library(data.table)  # 1.14.2
library(emoa)  # 0.5-0.1
library(mlr3misc)  # 0.10.0

library(arrow)

values = c("#386cb0", "#fdb462", "#7fc97f", "#ef3b2c", "#662506", "#a6cee3", "#984ea3")
results = readRDS("yahpo_data/results_mo.rds")
results[method == "randomx4", budget := 1 / 4, by = .(method, scenario, instance, targets, repl)]
results[method %nin% "randomx4", budget := 1, by = .(method, scenario, instance, targets, repl)]
results[, cumbudget := 0.0]
results[, cumbudget := as.double(cumsum(budget)), by = .(method, scenario, instance, targets, repl)]
results[, cumbudget_scaled := cumbudget / max(cumbudget), by = .(method, scenario, instance, targets, repl)]

dat = map_dtr(unique(results$scenario), function(scenario_) {
  map_dtr(unique(results$instance), function(instance_) {
    map_dtr(unique(results$targets), function(targets_) {
      tmp = results[scenario == scenario_ & instance == instance_ & targets == targets_]
      y_cols = if (targets_ == "val_accuracy_val_cross_entropy") {
        c("val_accuracy", "val_cross_entropy")
      } else {
        strsplit(targets_, split = "_")[[1L]]
      }
      tmp[, (y_cols) := lapply(.SD, function(x) (x - min(x)) / (max(x) - min(x))), .SDcols = y_cols]
      nadir = t(t(apply(tmp[, y_cols, with = FALSE], MARGIN = 2L, FUN = max) + 1L))
      pareto_ref = nondominated_points(t(unique(tmp[, y_cols, with = FALSE])))
        map_dtr(unique(tmp$method), function(method_) {
          map_dtr(unique(tmp$repl), function(repl_) {
            map_dtr(seq(0, 1, length.out = 101), function(budget_) {
              dat = unique(tmp[method == method_ & repl == repl_ & cumbudget_scaled <= budget_, y_cols, with = FALSE])
              if (nrow(dat) == 0L) return(data.table())
              pareto = nondominated_points(t(unique(dat)))
              hvi = hypervolume_indicator(pareto, o = pareto_ref, ref = nadir)
              data.table(scenario = scenario_, targets = targets_, instance = instance_, method = method_, repl = repl_, cumbudget_scaled = budget_, hvi = hvi, pareto = list(pareto))
            })
          })
        })
      })
   })
})

saveRDS(dat, 'yahpo_data/dat.rds')

dat_arrow <- copy(dat)
dat_arrow[, `:=`(
  pareto_nrow = vapply(pareto, nrow, integer(1)),   # rows  (k)
  pareto_ncol = vapply(pareto, ncol, integer(1))    # cols  (d)
)]
dat_arrow[, pareto := lapply(pareto, as.numeric)]
write_parquet(dat_arrow, 'yahpo_data/dat_arrow.parquet', compression='zstd')



agg = dat[, .(mean_hvi = mean(hvi), se_hvi = sd(hvi) / sqrt(.N)), by = .(cumbudget_scaled, method, scenario, instance, targets)]
agg[, method := factor(method, levels = c("random", "randomx4", "parego", "smsego", "ehvi", "mego", "mies"), labels = c("Random", "Random x4", "ParEGO", "SMS-EGO", "EHVI", "MEGO", "MIES"))]

saveRDS(agg, "yahpo_data/agg.rds")


methods = unique(agg$method)
ranks = map_dtr(unique(agg$scenario), function(scenario_) {
  map_dtr(unique(agg$instance), function(instance_) {
    map_dtr(unique(agg$targets), function(targets_) {
      map_dtr(unique(agg$cumbudget_scaled), function(cumbudget_scaled_) {
        res = agg[scenario == scenario_ & instance == instance_ & targets == targets_ & cumbudget_scaled == cumbudget_scaled_]
        if (nrow(res) == 0L) {
          return(data.table())
        }
        setorderv(res, "mean_hvi")
        data.table(rank = match(methods, res$method), method = methods, scenario = scenario_, instance = instance_, targets = targets_, cumbudget_scaled = cumbudget_scaled_)
      })
    })
  })
})

ranks_overall = ranks[, .(mean = mean(rank, na.rm = TRUE), se = sd(rank, na.rm = TRUE) / sqrt(sum(!is.na(rank)))), by = .(method, cumbudget_scaled)]


saveRDS(ranks, "yahpo_data/ranks.rds")
saveRDS(ranks_overall, "yahpo_data/ranks_overall.rds")