import http from 'k6/http';
import { check } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

const gatewayUrl = __ENV.GATEWAY_URL || 'http://127.0.0.1:32090';
const imagePath = __ENV.IMAGE_FILE;
const expectedIndex = Number(__ENV.EXPECTED_CLASS_INDEX);

if (!imagePath) {
  throw new Error('IMAGE_FILE is required');
}

const image = open(imagePath, 'b');
const applicationValidationFailed = new Rate('application_validation_failed');
const semanticTop1Correct = new Rate('semantic_top1_correct');
const inferenceDuration = new Trend('inference_duration_ms', true);
const validResponses = new Counter('valid_responses');

export const options = {
  scenarios: {
    smoke: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 1),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: Number(__ENV.PRE_ALLOCATED_VUS || 4),
      maxVUs: Number(__ENV.MAX_VUS || 32),
    },
  },
  thresholds: {
    http_req_failed: ['rate==0'],
    application_validation_failed: ['rate==0'],
  },
};

export default function () {
  const response = http.post(`${gatewayUrl}/v1/classify`, image, {
    headers: {
      'Content-Type': 'image/jpeg',
      'X-Request-Id': `k6-${__VU}-${__ITER}`,
    },
    timeout: __ENV.REQUEST_TIMEOUT || '30s',
  });

  let payload = null;
  try {
    payload = response.json();
  } catch (_) {
    payload = null;
  }

  const valid = check(response, {
    'HTTP status is 200': (r) => r.status === 200,
    'response schema is v1': () => payload?.schema_version === 1,
    'model identity is fixed': () =>
      payload?.model === 'resnet50' && payload?.weights === 'IMAGENET1K_V2',
    'top-k has five classes': () => Array.isArray(payload?.top_k) && payload.top_k.length === 5,
    'all service pods are identified': () =>
      Boolean(payload?.pods?.gateway && payload?.pods?.inference && payload?.pods?.postprocessor),
  });

  applicationValidationFailed.add(!valid);
  if (valid) {
    validResponses.add(1);
    inferenceDuration.add(payload.timings.inference_ms);
    if (Number.isInteger(expectedIndex)) {
      semanticTop1Correct.add(payload.top_k[0].index === expectedIndex);
    }
  }
}

