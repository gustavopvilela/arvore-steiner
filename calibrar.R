# Uso: Rscript calibrar.R sa|ag [tempo] [orcamento]
library(irace)

args <- commandArgs(trailingOnly = TRUE)
metodo <- args[1]
tempo <- if (length(args) >= 2) args[2] else "60"
orcamento <- if (length(args) >= 3) as.integer(args[3]) else 180L

parametros <- list(
  sa = '
alpha "--alpha " r (0.80, 0.99)
c     "--c "     r (0.5, 5)
p0    "--p0 "    r (0.50, 0.95)
pf    "--pf "    r (0.0001, 0.01)
pini  "--pini "  r (0.05, 0.95)
',
  ag = '
M     "--M "     i (10, 100)
t     "--t "     i (2, 5)
pcruz "--pcruz " r (0.5, 1)
pmut  "--pmut "  r (0.001, 0.05)
pini  "--pini "  r (0.05, 0.95)
')

inicial <- list(
  sa = data.frame(alpha = 0.9, c = 1, p0 = 0.9, pf = 0.001, pini = 0.5),
  ag = data.frame(M = 40L, t = 2L, pcruz = 1, pmut = 0.005, pini = 0.5))

# caminho absoluto sem normalizePath: no Linux ele seguiria o link .venv/bin/python até o Python do sistema
python <- if (.Platform$OS.type == "windows") file.path(getwd(), ".venv", "Scripts", "python.exe") else
  file.path(getwd(), ".venv", "bin", "python")

executar <- function(experiment, scenario) {
  cfg <- experiment$configuration
  saida <- system2(python, c(paste0(metodo, ".py"), experiment$instance,
                             "--semente", experiment$seed, "--tempo", tempo,
                             buildCommandLine(cfg, scenario$parameters$switches[names(cfg)])),
                   stdout = TRUE)
  list(cost = as.numeric(sub(".*gap=([0-9.]+).*", "\\1", tail(saida, 1))))
}

dir.create("calibracao", showWarnings = FALSE)
cenario <- list(
  parameters = readParameters(text = parametros[[metodo]]),
  initConfigurations = inicial[[metodo]],
  instances = c("c08", "c10", "c15", "d03", "d09", "d10", "d15", "d20"),
  targetRunner = executar,
  maxExperiments = orcamento,
  seed = 1,
  logFile = file.path("calibracao", paste0(metodo, ".Rdata")))

elites <- irace(cenario)
print(elites)
write.table(removeConfigurationsMetaData(elites), file.path("calibracao", paste0(metodo, "-elites.txt")),
            quote = FALSE, row.names = FALSE)
