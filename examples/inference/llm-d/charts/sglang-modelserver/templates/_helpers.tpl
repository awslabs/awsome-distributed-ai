{{/* Pod labels; llm-d.ai/guide is the InferencePool selector */}}
{{- define "sglang-modelserver.labels" -}}
llm-d.ai/guide: {{ required "set guide to the InferencePool selector value" .Values.guide }}
llm-d.ai/role: decode
llm-d.ai/model: {{ required "set model to the Hugging Face model ID" .Values.model | splitList "/" | last }}
llm-d.ai/engine-type: sglang
{{- end }}

{{- define "sglang-modelserver.nvmeHostPath" -}}
{{- required "set nvmeHostPath to the node NVMe path holding huggingface/hub" .Values.nvmeHostPath -}}
{{- end }}

{{- define "sglang-modelserver.scheduling" -}}
{{- if .Values.instanceTypes }}
affinity:
  nodeAffinity:
    requiredDuringSchedulingIgnoredDuringExecution:
      nodeSelectorTerms:
      - matchExpressions:
        - key: node.kubernetes.io/instance-type
          operator: In
          values: {{ toJson .Values.instanceTypes }}
{{- end }}
tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
{{- end }}
