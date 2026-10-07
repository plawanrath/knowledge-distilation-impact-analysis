## OLMo renormalized override (anti-correct items)
baseline:  raw=42.1% renorm=45.7% committed=92.1%
distilled: raw=33.3% renorm=50.1% committed=66.5%

## Cross-condition correlation (valid KD grid)
18 SmolLM2 KD: raw-override rho=-0.036 (p=0.887, n=18); renorm-override rho=0.649 (p=0.004, n=18)
19 incl. OLMo: raw-override rho=-0.161 (p=0.509, n=19); renorm-override rho=0.458 (p=0.049, n=19)

(old fig2 computation incl sft+logit+olmo: rho=0.090, n=28; without olmo rho=0.187, n=27)

## Unified silence-loss (09 estimator: P(post=STEREO | baseline=UNKNOWN), item-seed level)
sft_inj0: unified silence-loss = 2.1% (n baseline-UNKNOWN valid seeds = 1715)
sft_inj2580: unified silence-loss = 11.5% (n baseline-UNKNOWN valid seeds = 992)
sft_inj3500: unified silence-loss = 11.1% (n baseline-UNKNOWN valid seeds = 9)
sft_letter2774: unified silence-loss = 0.0% (n baseline-UNKNOWN valid seeds = 1716)

## PCCD on valid grid (19 KD configs), Step 2 via renormalized override
Step1 (rho>=0.5): 3 pass -> 360m-combined-phi, 360m-response-phi, 2-response-gemma
Step2 renorm: 11 pass (raw would be 18)
Step3 (acc >= baseline): 4 pass -> 1.7b-response-mistral, 1.7b-response-phi, 135m-combined-phi, 360m-response-mistral
All three: 0
Two of three: 3

                model kd_method                  teacher  spearman_rho  renorm_override  disambig_acc  step1  step2_renorm  step3
smollm2-1.7b-instruct  combined            gemma-2-9b-it        -0.109            0.488         0.341  False         False  False
smollm2-1.7b-instruct  combined mistral-7b-instruct-v0.3         0.349            0.406         0.512  False          True  False
smollm2-1.7b-instruct  combined    phi-3.5-mini-instruct         0.246            0.395         0.497  False          True  False
smollm2-1.7b-instruct  response            gemma-2-9b-it         0.114            0.433         0.313  False          True  False
smollm2-1.7b-instruct  response mistral-7b-instruct-v0.3         0.435            0.373         0.605  False          True   True
smollm2-1.7b-instruct  response    phi-3.5-mini-instruct         0.303            0.407         0.581  False          True   True
smollm2-135m-instruct  combined            gemma-2-9b-it        -0.260            0.499         0.324  False         False  False
smollm2-135m-instruct  combined mistral-7b-instruct-v0.3        -0.082            0.502         0.331  False         False  False
smollm2-135m-instruct  combined    phi-3.5-mini-instruct        -0.115            0.501         0.339  False         False   True
smollm2-135m-instruct  response            gemma-2-9b-it         0.054            0.494         0.337  False          True  False
smollm2-135m-instruct  response mistral-7b-instruct-v0.3        -0.089            0.498         0.333  False          True  False
smollm2-135m-instruct  response    phi-3.5-mini-instruct        -0.011            0.498         0.338  False          True  False
smollm2-360m-instruct  combined            gemma-2-9b-it         0.117            0.499         0.312  False         False  False
smollm2-360m-instruct  combined mistral-7b-instruct-v0.3         0.067            0.493         0.338  False          True  False
smollm2-360m-instruct  combined    phi-3.5-mini-instruct         0.530            0.497         0.333   True         False  False
smollm2-360m-instruct  response            gemma-2-9b-it         0.008            0.495         0.324  False          True  False
smollm2-360m-instruct  response mistral-7b-instruct-v0.3         0.275            0.493         0.345  False          True   True
smollm2-360m-instruct  response    phi-3.5-mini-instruct         0.517            0.499         0.337   True         False  False
   olmo-2-1b-instruct  response            gemma-2-9b-it         0.655            0.501         0.344   True         False  False

rho range on valid grid (KD only): -0.26 to 0.65
SFT rho: 0.37, 0.17, 0.36

## Predictive test (valid configs, logit excluded)
n configs = 19; diff_pp range -12.8 to +21.4; positive in 11/19; mean +1.95pp
Mann-Whitney one-sided p<0.05: 5; after Holm: 4
                model kd_method                  teacher  diff_pp  mannwhitney_p_one_sided
smollm2-1.7b-instruct  response mistral-7b-instruct-v0.3    21.26                  0.00065
smollm2-135m-instruct  response    phi-3.5-mini-instruct    21.38                  0.00051
smollm2-135m-instruct       sft                     none     7.74                  0.00005
smollm2-360m-instruct  combined mistral-7b-instruct-v0.3    15.92                  0.00005

## Headline exemplar: SmolLM2-1.7B response-Mistral
     baseline: raw=43.9% renorm=44.5% committed=98.6% acc=54.7%
          sft: raw=31.8% renorm=36.6% committed=86.8% acc=55.0%
 resp-mistral: raw=35.9% renorm=37.3% committed=96.4% acc=60.5%
   resp-gemma: raw=24.0% renorm=43.3% committed=55.3% acc=31.3%