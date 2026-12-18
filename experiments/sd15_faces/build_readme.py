"""README.template.md + results/tables.md -> README.md"""
t = open("README.template.md").read().replace("@@TABLES@@", open("results/tables.md").read().rstrip()).replace("@@TABLES_S2@@", open("results/tables_s2.md").read().rstrip())
open("README.md", "w").write(t)
print("wrote README.md")
