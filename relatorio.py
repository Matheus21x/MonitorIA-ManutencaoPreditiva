from main import df
from ydata_profiling import ProfileReport

profile = ProfileReport(df, title="Relatorio Maquinas", explorative=True)
profile.to_file("RelatorioMaquinasATT2.html")

