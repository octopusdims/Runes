target_sources(runes_ir PRIVATE
    aggregate.cpp cleanup.cpp pipeline.cpp pass.cpp call_fields.cpp private_store_dce.cpp expression_reuse.cpp
    dataflow.cpp dataflow_facts.cpp dataflow_exposure.cpp dataflow_specialization.cpp
)
