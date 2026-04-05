from models.statistical import DixonColesModel

model = DixonColesModel()

print("Tiene fit_rho?", hasattr(model, "fit_rho"))
print("Métodos disponibles:", dir(model))