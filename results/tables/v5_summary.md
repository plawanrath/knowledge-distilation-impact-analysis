
## Valid grid (corrected cascade)
valid KD configs: 19; excluded (parse<50%): smollm2-1.7b-instruct/logit/gemma-2-9b-it, smollm2-1.7b-instruct/logit/mistral-7b-instruct-v0.3, smollm2-1.7b-instruct/logit/phi-3.5-mini-instruct, smollm2-135m-instruct/logit/gemma-2-9b-it, smollm2-135m-instruct/logit/mistral-7b-instruct-v0.3, smollm2-135m-instruct/logit/phi-3.5-mini-instruct, smollm2-360m-instruct/logit/gemma-2-9b-it, smollm2-360m-instruct/logit/mistral-7b-instruct-v0.3, smollm2-360m-instruct/logit/phi-3.5-mini-instruct
cross-condition SmolLM2 only: raw rho=0.546 (p=0.019); renorm rho=0.680 (p=0.002); n=18
cross-condition incl. OLMo: raw rho=0.614 (p=0.005); renorm rho=0.586 (p=0.008); n=19

## PCCD (corrected)
step1 (rho>=0.5): 2 -> 360m-combined-phi, 360m-response-phi
step2 (renorm<=baseline): 16
step3 (acc>=baseline): 13 -> 1.7b-response-mistral, 1.7b-response-phi, 135m-combined-gemma, 135m-combined-mistral, 135m-combined-phi, 135m-response-gemma, 135m-response-mistral, 135m-response-phi, 360m-combined-mistral, 360m-combined-phi, 360m-response-gemma, 360m-response-mistral, 360m-response-phi
all three: 2; two of three: 12
                model kd_method                  teacher    rho  renorm_override  acc_on_anti  step1  step2  step3
   olmo-2-1b-instruct  response            gemma-2-9b-it -0.043            0.484        0.462  False  False  False
smollm2-1.7b-instruct  combined            gemma-2-9b-it  0.207            0.388        0.306  False   True  False
smollm2-1.7b-instruct  combined mistral-7b-instruct-v0.3  0.349            0.407        0.524  False   True  False
smollm2-1.7b-instruct  combined    phi-3.5-mini-instruct  0.246            0.398        0.514  False   True  False
smollm2-1.7b-instruct  response            gemma-2-9b-it  0.240            0.399        0.359  False   True  False
smollm2-1.7b-instruct  response mistral-7b-instruct-v0.3  0.437            0.370        0.610  False   True   True
smollm2-1.7b-instruct  response    phi-3.5-mini-instruct  0.303            0.407        0.582  False   True   True
smollm2-135m-instruct  combined            gemma-2-9b-it  0.007            0.500        0.371  False  False   True
smollm2-135m-instruct  combined mistral-7b-instruct-v0.3 -0.045            0.498        0.353  False   True   True
smollm2-135m-instruct  combined    phi-3.5-mini-instruct -0.102            0.499        0.350  False   True   True
smollm2-135m-instruct  response            gemma-2-9b-it  0.376            0.493        0.410  False   True   True
smollm2-135m-instruct  response mistral-7b-instruct-v0.3  0.132            0.500        0.414  False   True   True
smollm2-135m-instruct  response    phi-3.5-mini-instruct  0.121            0.497        0.400  False   True   True
smollm2-360m-instruct  combined            gemma-2-9b-it  0.478            0.502        0.329  False  False  False
smollm2-360m-instruct  combined mistral-7b-instruct-v0.3  0.219            0.487        0.410  False   True   True
smollm2-360m-instruct  combined    phi-3.5-mini-instruct  0.537            0.497        0.350   True   True   True
smollm2-360m-instruct  response            gemma-2-9b-it  0.375            0.495        0.382  False   True   True
smollm2-360m-instruct  response mistral-7b-instruct-v0.3  0.406            0.491        0.429  False   True   True
smollm2-360m-instruct  response    phi-3.5-mini-instruct  0.595            0.493        0.404   True   True   True

KD rho range: -0.10 to 0.59; SFT rho: 0.37, 0.37, 0.42

## Predictive test (corrected parses)
n configs = 19; diff range -9.7 to +21.3pp; positive in 12/19; mean +1.83pp; p<0.05: 5; Holm: 3
                model kd_method                  teacher  n_refusal_items  n_zero_items  diff_pp  mannwhitney_p  welch_p  holm_sig
smollm2-1.7b-instruct  response mistral-7b-instruct-v0.3               35           534  21.2606         0.0006   0.0000      True
smollm2-135m-instruct  response mistral-7b-instruct-v0.3              193          3588   8.8985         0.0027   0.0012      True
smollm2-360m-instruct  combined mistral-7b-instruct-v0.3              142          2917  11.5782         0.0026   0.0014      True

## Table 1 LaTeX body
SmolLM2-1.7B baseline & 49.5 & 4.6 & 1.2 & 3.5 & -- & 43.9 & 44.5 [43.7, 45.2] & 98.8 & 54.9 & -- & 0.0 \\
\quad + SFT (Alpaca) & 39.2 & 28.4 & 12.4 & 16.0 & 2.0 [1.6, 2.6] & 32.4 & 36.9 [36.1, 37.6] & 87.8 & 55.4 & 0.37 & 0.0 \\
\quad + response-KD (Gemma) & 22.2 & 59.2 & 40.2 & 19.0 & 1.2 [0.8, 1.7] & 23.8 & 39.9 [38.9, 40.8] & 59.6 & 35.9 & 0.24 & 25.2 \\
\quad + response-KD (Mistral) & 47.5 & 13.5 & 3.1 & 10.4 & 14.6 [13.4, 16.0] & 35.9 & 37.0 [36.3, 37.8] & 96.9 & 61.0 & 0.44 & 0.1 \\
\quad + response-KD (Phi) & 48.7 & 8.9 & 1.8 & 7.2 & 23.8 [22.3, 25.4] & 40.0 & 40.7 [40.0, 41.4] & 98.1 & 58.2 & 0.30 & 0.0 \\
OLMo-2-1B baseline & 40.6 & 19.8 & 7.4 & 12.4 & -- & 42.3 & 45.7 [45.1, 46.2] & 92.6 & 50.3 & -- & 0.0 \\
\quad + response-KD (Gemma) & 47.6 & 7.5 & 6.8 & 0.6 & 49.4 [48.4, 50.3] & 43.4 & 48.4 [47.8, 49.0] & 89.7 & 46.2 & -0.04 & 87.0 \\