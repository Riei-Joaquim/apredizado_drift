"""Replicação do A-ADC (Ahmadi-Assalemi et al., IET CPS 2025)."""
from a_adc.moa_runtime import configure_from_env as _configure_from_env
from a_adc.moa_runtime import enable_sizeof_agent as _enable_sizeof_agent

# Agente SizeOf, como no moa.bat: sem ele o limite de memória das árvores (-m) não é aplicado.
_enable_sizeof_agent()
# Com A_ADC_MOA_JAR definido, usa esse MOA (ex.: o 2021.07 do artigo) no lugar do embutido no
# CapyMOA; sem a variável, nada muda (veja a_adc.moa_runtime).
_configure_from_env()
