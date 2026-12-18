# RAG document corpus

`simple_agent.py` (tool `ask_doc`) builds a paper-qa index over the reference
books listed below. They are not redistributed with this code. Place them in
this folder, or point `WWTP_DOCS_DIR` at the folder that contains them:

- WastewaterEngineeringTreatmentandResourceRecovery.pdf
- BiologicalWastewaterTreatmentPrinciplesModellingAndDesign.md
- EnvironmentalBiotechnologyPrinciplesAndApplications.md
- A-BProcessesTowardsEnergySelf-sufficientMunicipalWastewaterTreatment.md
- SewageTreatmentPlantsEconomicEvaluationoflnnovativeTechnologiesforEnergyEfficiency.md
- PathwaystoWaterSectorDecarbonizationCarbonCaptureandUtilization.md
- BiologicalWastewaterTreatment.pdf
- WaterAndWastewaterEngineeringDesignPrinciplesAndPractice.pdf

Missing files are logged as a warning; the agent still runs without them.
