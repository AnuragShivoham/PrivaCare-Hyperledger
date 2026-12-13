package main

import (
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"fmt"
	"github.com/hyperledger/fabric-protos-go/ledger/queryresult"
	"google.golang.org/protobuf/types/known/timestamppb"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/golang/protobuf/ptypes/timestamp"
	"github.com/hyperledger/fabric-chaincode-go/shim"
	"github.com/hyperledger/fabric-chaincode-go/shimtest"
	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

// testIdentity simulates a Fabric client identity.
type testIdentity struct {
	mspID string
	ous   []string
}

func (i *testIdentity) GetID() (string, error) {
	return "x509::test-user", nil
}

func (i *testIdentity) GetMSPID() (string, error) {
	return i.mspID, nil
}

func (i *testIdentity) GetAttributeValue(name string) (string, bool, error) {
	return "", false, nil
}

func (i *testIdentity) AssertAttributeValue(name, value string) error {
	return fmt.Errorf("attribute not available in test identity")
}

func (i *testIdentity) GetX509Certificate() (*x509.Certificate, error) {
	return &x509.Certificate{
		Subject: pkix.Name{
			OrganizationalUnit: i.ous,
		},
	}, nil
}

func newTestContext(mspID string, ous ...string) (*contractapi.TransactionContext, *shimtest.MockStub) {
	stub := shimtest.NewMockStub("medibell-test", nil)

	ctx := &contractapi.TransactionContext{}
	ctx.SetStub(stub)
	ctx.SetClientIdentity(&testIdentity{
		mspID: mspID,
		ous:   ous,
	})

	return ctx, stub
}

func TestContractSchemaBuilds(t *testing.T) {
	_, err := contractapi.NewChaincode(&SmartContract{})
	if err != nil {
		t.Fatalf("Contract API schema generation failed: %v", err)
	}
}

func TestCallerMSP(t *testing.T) {
	ctx, _ := newTestContext("HospitalOrg1MSP")

	got, err := callerMSP(ctx)
	if err != nil {
		t.Fatalf("callerMSP returned error: %v", err)
	}

	if got != "HospitalOrg1MSP" {
		t.Fatalf("expected HospitalOrg1MSP, got %s", got)
	}
}

func TestIsOrganizationAdmin(t *testing.T) {
	tests := []struct {
		name string
		ous  []string
		want bool
	}{
		{"admin OU", []string{"admin"}, true},
		{"case insensitive admin OU", []string{"Admin"}, true},
		{"peer OU only", []string{"peer"}, false},
		{"client OU only", []string{"client"}, false},
		{"no OU", nil, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := newTestContext("HospitalOrg1MSP", tt.ous...)

			got, err := isOrganizationAdmin(ctx)
			if err != nil {
				t.Fatalf("isOrganizationAdmin returned error: %v", err)
			}

			if got != tt.want {
				t.Fatalf("expected admin=%v, got %v", tt.want, got)
			}
		})
	}
}

func TestRequireRegisteredHospital(t *testing.T) {
	ctx, stub := newTestContext("HospitalOrg1MSP")

	stub.State["HOSPITAL_HospitalOrg1MSP"] = []byte(`{"docType":"hospital","mspId":"HospitalOrg1MSP"}`)

	got, err := requireRegisteredHospital(ctx)
	if err != nil {
		t.Fatalf("registered hospital was rejected: %v", err)
	}

	if got != "HospitalOrg1MSP" {
		t.Fatalf("expected HospitalOrg1MSP, got %s", got)
	}
}

func TestRequireRegisteredHospitalRejectsUnknownMSP(t *testing.T) {
	ctx, _ := newTestContext("HospitalOrg5MSP")

	_, err := requireRegisteredHospital(ctx)
	if err == nil {
		t.Fatal("expected unregistered MSP to be rejected")
	}
}

type txTimestampErrorStub struct {
	shim.ChaincodeStubInterface
	err error
}

func (s *txTimestampErrorStub) GetTxTimestamp() (*timestamp.Timestamp, error) {
	return nil, s.err
}

type txTimestampErrorContext struct {
	contractapi.TransactionContextInterface
	stub shim.ChaincodeStubInterface
}

func (c *txTimestampErrorContext) GetStub() shim.ChaincodeStubInterface {
	return c.stub
}

func TestCreateTrainingRoundPropagatesTimestampError(t *testing.T) {
	contract := &SmartContract{}
	_, stub := newTestContext("HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

	expectedErr := fmt.Errorf("simulated transaction timestamp failure")
	roundID := "round-timestamp-error"

	err := runMembershipTx(
		stub,
		"round-timestamp-error-tx",
		"HospitalOrg1MSP",
		nil,
		func(ctx contractapi.TransactionContextInterface) error {
			failingStub := &txTimestampErrorStub{
				ChaincodeStubInterface: stub,
				err:                    expectedErr,
			}
			failingContext := &txTimestampErrorContext{
				TransactionContextInterface: ctx,
				stub:                        failingStub,
			}

			return contract.CreateTrainingRound(
				failingContext,
				roundID,
				`["HospitalOrg1MSP"]`,
				1.0,
				0.00001,
				"AnalyticGaussian",
			)
		},
	)

	if err == nil || err.Error() != expectedErr.Error() {
		t.Fatalf("expected timestamp error %v, got %v", expectedErr, err)
	}

	if stub.State["ROUND_"+roundID] != nil {
		t.Fatal("training round was written despite timestamp failure")
	}
}

func TestTransactionMetadata(t *testing.T) {
	ctx, stub := newTestContext("HospitalOrg1MSP")

	stub.MockTransactionStart("test-transaction-001")
	defer stub.MockTransactionEnd("test-transaction-001")

	txID, timestamp, err := transactionMetadata(ctx)
	if err != nil {
		t.Fatalf("transactionMetadata returned error: %v", err)
	}

	if txID != "test-transaction-001" {
		t.Fatalf("unexpected transaction ID: %s", txID)
	}

	if timestamp == "" {
		t.Fatal("transaction timestamp is empty")
	}

	if _, err := time.Parse(time.RFC3339Nano, timestamp); err != nil {
		t.Fatalf("invalid RFC3339Nano timestamp %q: %v", timestamp, err)
	}
}

// runMembershipTx executes one chaincode method as a specific Fabric identity.
func runMembershipTx(
	stub *shimtest.MockStub,
	txID string,
	mspID string,
	ous []string,
	fn func(contractapi.TransactionContextInterface) error,
) error {
	stub.MockTransactionStart(txID)
	defer stub.MockTransactionEnd(txID)

	ctx := &contractapi.TransactionContext{}
	ctx.SetStub(stub)
	ctx.SetClientIdentity(&testIdentity{mspID: mspID, ous: ous})

	return fn(ctx)
}

func seedRegisteredHospital(t *testing.T, stub *shimtest.MockStub, mspID string) {
	t.Helper()

	hospital := Hospital{
		DocType:    "hospital",
		HospitalID: mspID,
		Name:       "Test Hospital " + mspID,
		MSPID:      mspID,
	}

	data, err := json.Marshal(hospital)
	if err != nil {
		t.Fatal(err)
	}
	stub.State["HOSPITAL_"+mspID] = data
}

func seedMembershipRequest(
	t *testing.T,
	stub *shimtest.MockStub,
	applicant string,
	approvals []string,
) {
	t.Helper()

	request := MembershipRequest{
		DocType:     "membershipRequest",
		MSPID:       applicant,
		HospitalID:  applicant,
		Name:        "Applicant Hospital",
		Status:      membershipPending,
		Approvals:   approvals,
		RequestedBy: applicant,
	}

	data, err := json.Marshal(request)
	if err != nil {
		t.Fatal(err)
	}
	stub.State[membershipKey(applicant)] = data
}

func readMembershipRequest(
	t *testing.T,
	stub *shimtest.MockStub,
	applicant string,
) MembershipRequest {
	t.Helper()

	var request MembershipRequest
	data := stub.State[membershipKey(applicant)]
	if data == nil {
		t.Fatal("membership request missing from ledger")
	}
	if err := json.Unmarshal(data, &request); err != nil {
		t.Fatalf("invalid membership request JSON: %v", err)
	}
	return request
}

func TestMembershipLifecycle(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"

	stub := shimtest.NewMockStub("membership-test", nil)
	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg2MSP")

	// Applicant creates a request.
	err := runMembershipTx(stub, "request-001", applicant, []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.RequestMembership(ctx, applicant, "New Hospital")
		})
	if err != nil {
		t.Fatalf("valid request failed: %v", err)
	}

	request := readMembershipRequest(t, stub, applicant)
	if request.Status != membershipPending {
		t.Fatalf("expected PENDING, got %s", request.Status)
	}

	// First approval.
	err = runMembershipTx(stub, "approve-001", "HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ApproveMembership(ctx, applicant)
		})
	if err != nil {
		t.Fatalf("first approval failed: %v", err)
	}

	// Duplicate approval must be rejected.
	err = runMembershipTx(stub, "approve-duplicate", "HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ApproveMembership(ctx, applicant)
		})
	if err == nil {
		t.Fatal("duplicate approval was accepted")
	}

	// Second distinct approval.
	err = runMembershipTx(stub, "approve-002", "HospitalOrg2MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ApproveMembership(ctx, applicant)
		})
	if err != nil {
		t.Fatalf("second approval failed: %v", err)
	}

	// An approving hospital activates the applicant.
	err = runMembershipTx(stub, "activate-001", "HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ActivateMembership(ctx, applicant)
		})
	if err != nil {
		t.Fatalf("activation failed: %v", err)
	}

	request = readMembershipRequest(t, stub, applicant)
	if request.Status != membershipActive {
		t.Fatalf("expected ACTIVE, got %s", request.Status)
	}
	if request.ActivatedBy != "HospitalOrg1MSP" {
		t.Fatalf("unexpected activator: %s", request.ActivatedBy)
	}
	if request.ApprovedBy != "HospitalOrg1MSP,HospitalOrg2MSP" {
		t.Fatalf("unexpected approval list: %s", request.ApprovedBy)
	}

	if err := validateRegisteredHospitalRecord(
		testContextForMembershipRead(stub, applicant), applicant,
	); err != nil {
		t.Fatalf("activated hospital record invalid: %v", err)
	}

	// Repeated activation must fail.
	err = runMembershipTx(stub, "activate-002", "HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ActivateMembership(ctx, applicant)
		})
	if err == nil {
		t.Fatal("repeated activation was accepted")
	}
}

func TestMembershipActivationRejectsInsufficientApprovals(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"
	stub := shimtest.NewMockStub("membership-test", nil)

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedMembershipRequest(t, stub, applicant, []string{"HospitalOrg1MSP"})

	err := runMembershipTx(stub, "insufficient-001", "HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ActivateMembership(ctx, applicant)
		})
	if err == nil {
		t.Fatal("activation with one approval was accepted")
	}
	if stub.State["HOSPITAL_"+applicant] != nil {
		t.Fatal("hospital record unexpectedly created")
	}
}

func TestMembershipActivationRejectsNonApprover(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"
	stub := shimtest.NewMockStub("membership-test", nil)

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg2MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg3MSP")
	seedMembershipRequest(t, stub, applicant,
		[]string{"HospitalOrg1MSP", "HospitalOrg2MSP"})

	err := runMembershipTx(stub, "nonapprover-001", "HospitalOrg3MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ActivateMembership(ctx, applicant)
		})
	if err == nil {
		t.Fatal("non-approving hospital activated membership")
	}
	if stub.State["HOSPITAL_"+applicant] != nil {
		t.Fatal("hospital record unexpectedly created")
	}
}

func TestMembershipRejectsTamperedRequestIdentity(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"
	stub := shimtest.NewMockStub("membership-test", nil)

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg2MSP")

	tampered := MembershipRequest{
		DocType:    "membershipRequest",
		MSPID:      "HospitalOrg6MSP",
		HospitalID: "HospitalOrg6MSP",
		Name:       "Tampered Hospital",
		Status:     membershipPending,
		Approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
	}
	data, err := json.Marshal(tampered)
	if err != nil {
		t.Fatal(err)
	}
	stub.State[membershipKey(applicant)] = data

	for _, method := range []string{"approve", "activate"} {
		t.Run(method, func(t *testing.T) {
			err := runMembershipTx(stub, "tampered-"+method,
				"HospitalOrg1MSP", []string{"admin"},
				func(ctx contractapi.TransactionContextInterface) error {
					if method == "approve" {
						return contract.ApproveMembership(ctx, applicant)
					}
					return contract.ActivateMembership(ctx, applicant)
				})
			if err == nil {
				t.Fatalf("%s accepted tampered request identity", method)
			}
		})
	}

	if stub.State["HOSPITAL_"+applicant] != nil {
		t.Fatal("tampered request created hospital record")
	}
}

func TestActivateMembershipRejectsRemainingInvalidCases(t *testing.T) {
	cases := []struct {
		name              string
		applicant         string
		caller            string
		ous               []string
		registered        []string
		approvals         []string
		request           bool
		malformedJSON     bool
		status            string
		existingApplicant bool
	}{
		{
			name:       "empty applicant",
			applicant:  "",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP"},
		},
		{
			name:       "non admin activator",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"client"},
			registered: []string{"HospitalOrg1MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			request:    true,
		},
		{
			name:       "unregistered activator",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg3MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			request:    true,
		},
		{
			name:       "missing request",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP"},
		},
		{
			name:          "malformed request JSON",
			applicant:     "HospitalOrg5MSP",
			caller:        "HospitalOrg1MSP",
			ous:           []string{"admin"},
			registered:    []string{"HospitalOrg1MSP"},
			request:       true,
			malformedJSON: true,
		},
		{
			name:       "request not pending",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			request:    true,
			status:     membershipActive,
		},
		{
			name:       "self approval in stored request",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP", "HospitalOrg5MSP"},
			request:    true,
		},
		{
			name:       "unregistered approver",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			request:    true,
		},
		{
			name:       "duplicate approvals do not satisfy quorum",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: []string{"HospitalOrg1MSP"},
			approvals:  []string{"HospitalOrg1MSP", "HospitalOrg1MSP"},
			request:    true,
		},
		{
			name:              "applicant already registered",
			applicant:         "HospitalOrg5MSP",
			caller:            "HospitalOrg1MSP",
			ous:               []string{"admin"},
			registered:        []string{"HospitalOrg1MSP", "HospitalOrg2MSP", "HospitalOrg5MSP"},
			approvals:         []string{"HospitalOrg1MSP", "HospitalOrg2MSP"},
			request:           true,
			existingApplicant: true,
		},
	}

	contract := &SmartContract{}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := shimtest.NewMockStub("activation-edge-test", nil)

			for _, msp := range tc.registered {
				seedRegisteredHospital(t, stub, msp)
			}

			if tc.request {
				if tc.malformedJSON {
					stub.State[membershipKey(tc.applicant)] = []byte("{invalid-json")
				} else {
					status := tc.status
					if status == "" {
						status = membershipPending
					}

					request := MembershipRequest{
						DocType:    "membershipRequest",
						MSPID:      tc.applicant,
						HospitalID: tc.applicant,
						Name:       "Applicant Hospital",
						Status:     status,
						Approvals:  tc.approvals,
					}

					data, err := json.Marshal(request)
					if err != nil {
						t.Fatal(err)
					}
					stub.State[membershipKey(tc.applicant)] = data
				}
			}

			err := runMembershipTx(
				stub,
				"activate-edge-"+tc.name,
				tc.caller,
				tc.ous,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.ActivateMembership(ctx, tc.applicant)
				},
			)

			if err == nil {
				t.Fatal("invalid activation request was accepted")
			}

			if !tc.existingApplicant && tc.applicant != "" &&
				stub.State["HOSPITAL_"+tc.applicant] != nil {
				t.Fatal("rejected activation created applicant hospital record")
			}
		})
	}
}

func TestMembershipRequestRejectsNonAdmin(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"
	stub := shimtest.NewMockStub("membership-test", nil)

	err := runMembershipTx(stub, "nonadmin-001", applicant, []string{"client"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.RequestMembership(ctx, applicant, "Unauthorized Hospital")
		})
	if err == nil {
		t.Fatal("non-admin identity was allowed to request membership")
	}
	if stub.State[membershipKey(applicant)] != nil {
		t.Fatal("non-admin request was written to ledger")
	}
}

func TestRequestMembershipRejectsInvalidInputsAndExistingRecords(t *testing.T) {
	cases := []struct {
		name         string
		caller       string
		hospitalID   string
		hospitalName string
		registered   bool
		existing     bool
	}{
		{
			name:         "empty caller MSP",
			caller:       "",
			hospitalID:   "",
			hospitalName: "New Hospital",
		},
		{
			name:         "hospital ID differs from caller MSP",
			caller:       "HospitalOrg5MSP",
			hospitalID:   "HospitalOrg6MSP",
			hospitalName: "New Hospital",
		},
		{
			name:         "empty hospital name",
			caller:       "HospitalOrg5MSP",
			hospitalID:   "HospitalOrg5MSP",
			hospitalName: "",
		},
		{
			name:         "whitespace hospital name",
			caller:       "HospitalOrg5MSP",
			hospitalID:   "HospitalOrg5MSP",
			hospitalName: "   ",
		},
		{
			name:         "hospital already registered",
			caller:       "HospitalOrg5MSP",
			hospitalID:   "HospitalOrg5MSP",
			hospitalName: "New Hospital",
			registered:   true,
		},
		{
			name:         "membership request already exists",
			caller:       "HospitalOrg5MSP",
			hospitalID:   "HospitalOrg5MSP",
			hospitalName: "New Hospital",
			existing:     true,
		},
	}

	contract := &SmartContract{}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := shimtest.NewMockStub("membership-request-edge-test", nil)

			if tc.registered {
				seedRegisteredHospital(t, stub, tc.caller)
			}

			if tc.existing {
				seedMembershipRequest(t, stub, tc.caller, nil)
			}

			err := runMembershipTx(
				stub,
				"request-edge-"+tc.name,
				tc.caller,
				[]string{"admin"},
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.RequestMembership(
						ctx,
						tc.hospitalID,
						tc.hospitalName,
					)
				},
			)

			if err == nil {
				t.Fatal("invalid membership request was accepted")
			}

			if !tc.existing && stub.State[membershipKey(tc.caller)] != nil {
				t.Fatal("rejected request unexpectedly wrote membership state")
			}
		})
	}
}

func testContextForMembershipRead(
	stub *shimtest.MockStub,
	mspID string,
) contractapi.TransactionContextInterface {
	ctx := &contractapi.TransactionContext{}
	ctx.SetStub(stub)
	ctx.SetClientIdentity(&testIdentity{mspID: mspID, ous: []string{"admin"}})
	return ctx
}

func TestRequireRegisteredHospitalRejectsInvalidRecords(t *testing.T) {
	cases := []struct {
		name string
		data string
	}{
		{
			name: "malformed JSON",
			data: `{"docType":"hospital"`,
		},
		{
			name: "wrong document type",
			data: `{"docType":"membership","mspId":"HospitalOrg1MSP"}`,
		},
		{
			name: "MSP identity mismatch",
			data: `{"docType":"hospital","mspId":"HospitalOrg2MSP"}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, stub := newTestContext("HospitalOrg1MSP")
			stub.State["HOSPITAL_HospitalOrg1MSP"] = []byte(tc.data)

			_, err := requireRegisteredHospital(ctx)
			if err == nil {
				t.Fatal("expected invalid hospital record to be rejected")
			}
		})
	}
}

func TestCreateTrainingRoundRejectsInvalidInputs(t *testing.T) {
	tests := []struct {
		name         string
		roundID      string
		participants string
		epsilon      float64
		delta        float64
		mechanism    string
		wantError    string
		seedOrg2     bool
	}{
		{"empty round ID", "", `["HospitalOrg1MSP"]`, 1, 0.00001, "Gaussian", "round ID cannot be empty", false},
		{"zero epsilon", "round-zero-epsilon", `["HospitalOrg1MSP"]`, 0, 0.00001, "Gaussian", "epsilon", false},
		{"negative epsilon", "round-negative-epsilon", `["HospitalOrg1MSP"]`, -1, 0.00001, "Gaussian", "epsilon", false},
		{"zero delta", "round-zero-delta", `["HospitalOrg1MSP"]`, 1, 0, "Gaussian", "delta", false},
		{"delta equals one", "round-one-delta", `["HospitalOrg1MSP"]`, 1, 1, "Gaussian", "delta", false},
		{"empty mechanism", "round-empty-mechanism", `["HospitalOrg1MSP"]`, 1, 0.00001, "  ", "mechanism", false},
		{"malformed participants JSON", "round-malformed-json", `{invalid`, 1, 0.00001, "Gaussian", "participants must be a JSON array", false},
		{"empty participants", "round-empty-participants", `[]`, 1, 0.00001, "Gaussian", "at least one participant", false},
		{"duplicate participant", "round-duplicate-participant", `["HospitalOrg1MSP","HospitalOrg1MSP"]`, 1, 0.00001, "Gaussian", "duplicate participant", false},
		{"blank participant", "round-blank-participant", `["HospitalOrg1MSP",""]`, 1, 0.00001, "Gaussian", "cannot be empty", false},
		{"unregistered participant", "round-unregistered-participant", `["HospitalOrg1MSP","HospitalOrg9MSP"]`, 1, 0.00001, "Gaussian", "is not registered", false},
		{"caller excluded", "round-caller-excluded", `["HospitalOrg2MSP"]`, 1, 0.00001, "Gaussian", "must be included", true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, stub := newTestContext("HospitalOrg1MSP")
			seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
			if tc.seedOrg2 {
				seedRegisteredHospital(t, stub, "HospitalOrg2MSP")
			}

			contract := &SmartContract{}
			err := runMembershipTx(
				stub,
				"invalid-"+tc.name,
				"HospitalOrg1MSP",
				nil,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.CreateTrainingRound(
						ctx,
						tc.roundID,
						tc.participants,
						tc.epsilon,
						tc.delta,
						tc.mechanism,
					)
				},
			)

			if err == nil {
				t.Fatal("expected invalid training round input to be rejected")
			}
			if !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("expected error containing %q, got %v", tc.wantError, err)
			}
			if stub.State["ROUND_"+tc.roundID] != nil {
				t.Fatal("rejected training round unexpectedly wrote ledger state")
			}
		})
	}
}

func TestCreateTrainingRoundValid(t *testing.T) {
	contract := &SmartContract{}
	_, stub := newTestContext("HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg2MSP")

	roundID := "create-round-valid-001"
	txID := "create-round-valid-tx-001"

	err := runMembershipTx(
		stub,
		txID,
		"HospitalOrg1MSP",
		nil,
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.CreateTrainingRound(
				ctx,
				roundID,
				`["HospitalOrg1MSP","HospitalOrg2MSP"]`,
				1.0,
				0.00001,
				"AnalyticGaussian",
			)
		},
	)
	if err != nil {
		t.Fatalf("valid training round creation failed: %v", err)
	}

	data := stub.State["ROUND_"+roundID]
	if data == nil {
		t.Fatal("training round was not written to ledger state")
	}

	var got TrainingRound
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("failed to decode training round: %v", err)
	}

	if got.DocType != "trainingRound" ||
		got.RoundID != roundID ||
		len(got.Participants) != 2 ||
		got.Participants[0] != "HospitalOrg1MSP" ||
		got.Participants[1] != "HospitalOrg2MSP" ||
		got.Epsilon != 1.0 ||
		got.Delta != 0.00001 ||
		got.Mechanism != "AnalyticGaussian" ||
		got.Status != "RECORDED" ||
		got.SubmittedBy != "HospitalOrg1MSP" ||
		got.TxID != txID {
		t.Fatalf("unexpected training round record: %+v", got)
	}

	if got.Timestamp == "" {
		t.Fatal("training round timestamp is empty")
	}
	if _, err := time.Parse(time.RFC3339Nano, got.Timestamp); err != nil {
		t.Fatalf("training round timestamp is invalid: %q: %v", got.Timestamp, err)
	}
}

func TestCreateTrainingRoundRejectsDuplicate(t *testing.T) {
	contract := &SmartContract{}
	_, stub := newTestContext("HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

	roundID := "create-round-duplicate-001"
	create := func(txID string) error {
		return runMembershipTx(
			stub,
			txID,
			"HospitalOrg1MSP",
			nil,
			func(ctx contractapi.TransactionContextInterface) error {
				return contract.CreateTrainingRound(
					ctx,
					roundID,
					`["HospitalOrg1MSP"]`,
					1.0,
					0.00001,
					"AnalyticGaussian",
				)
			},
		)
	}

	if err := create("create-round-first-tx"); err != nil {
		t.Fatalf("initial training round creation failed: %v", err)
	}

	original := append([]byte(nil), stub.State["ROUND_"+roundID]...)
	if len(original) == 0 {
		t.Fatal("initial training round was not written")
	}

	if err := create("create-round-duplicate-tx"); err == nil {
		t.Fatal("duplicate training round ID was accepted")
	}

	current := stub.State["ROUND_"+roundID]
	if string(current) != string(original) {
		t.Fatal("duplicate attempt changed the original training round")
	}
}

func TestCreateTrainingRoundRejectsInvalidParticipantRecord(t *testing.T) {
	_, stub := newTestContext("HospitalOrg1MSP")

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

	// The key exists, but the stored record claims a different MSP identity.
	stub.State["HOSPITAL_HospitalOrg2MSP"] = []byte(
		`{"docType":"hospital","mspId":"HospitalOrg3MSP"}`,
	)

	contract := &SmartContract{}

	err := runMembershipTx(
		stub,
		"test-invalid-participant-round",
		"HospitalOrg1MSP",
		[]string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.CreateTrainingRound(
				ctx,
				"test-invalid-participant-round",
				`["HospitalOrg1MSP","HospitalOrg2MSP"]`,
				1.0,
				0.00001,
				"TEST_ONLY",
			)
		},
	)

	if err == nil {
		t.Fatal("expected invalid participant hospital record to be rejected")
	}

	if stub.State["ROUND_test-invalid-participant-round"] != nil {
		t.Fatal("training round must not be written for an invalid participant")
	}
}

func TestRegisterModelValidRoundAndDuplicate(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")
	_ = ctx

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

	round := TrainingRound{
		DocType:      "trainingRound",
		RoundID:      "register-model-round-001",
		Participants: []string{"HospitalOrg1MSP"},
		Epsilon:      1,
		Delta:        0.00001,
		Mechanism:    "AnalyticGaussian",
		Status:       "RECORDED",
		SubmittedBy:  "HospitalOrg1MSP",
	}

	data, err := json.Marshal(round)
	if err != nil {
		t.Fatal(err)
	}
	stub.State["ROUND_"+round.RoundID] = data

	register := func(txID string) error {
		return runMembershipTx(
			stub,
			txID,
			"HospitalOrg1MSP",
			nil,
			func(ctx contractapi.TransactionContextInterface) error {
				return contract.RegisterModel(
					ctx,
					"test-model",
					"1.0.0",
					strings.Repeat("a", 64),
					round.RoundID,
					1,
					0.00001,
				)
			},
		)
	}

	if err := register("register-model-valid-001"); err != nil {
		t.Fatalf("valid model registration failed: %v", err)
	}

	key := "MODEL_test-model_1.0.0"
	var model Model

	if err := json.Unmarshal(stub.State[key], &model); err != nil {
		t.Fatalf("failed to decode registered model: %v", err)
	}

	if model.DocType != "model" ||
		model.ModelID != "test-model" ||
		model.Version != "1.0.0" ||
		model.RoundID != round.RoundID ||
		model.SubmittedBy != "HospitalOrg1MSP" {
		t.Fatalf("unexpected registered model: %+v", model)
	}

	if err := register("register-model-duplicate-001"); err == nil {
		t.Fatal("duplicate model version was accepted")
	}
}

func TestRegisterModelRejectsInvalidRounds(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*TrainingRound)
	}{
		{
			name: "wrong document type",
			mutate: func(r *TrainingRound) {
				r.DocType = "hospital"
			},
		},
		{
			name: "mismatched round ID",
			mutate: func(r *TrainingRound) {
				r.RoundID = "different-round"
			},
		},
		{
			name: "invalid status",
			mutate: func(r *TrainingRound) {
				r.Status = "PENDING"
			},
		},
		{
			name: "empty mechanism",
			mutate: func(r *TrainingRound) {
				r.Mechanism = "  "
			},
		},
		{
			name: "empty participants",
			mutate: func(r *TrainingRound) {
				r.Participants = nil
			},
		},
		{
			name: "blank participant",
			mutate: func(r *TrainingRound) {
				r.Participants = []string{" "}
			},
		},
		{
			name: "duplicate participants",
			mutate: func(r *TrainingRound) {
				r.Participants = []string{
					"HospitalOrg1MSP",
					"HospitalOrg1MSP",
				}
			},
		},
		{
			name: "unregistered participant",
			mutate: func(r *TrainingRound) {
				r.Participants = []string{"HospitalOrg1MSP", "HospitalOrg9MSP"}
			},
		},
		{
			name: "submitter not participant",
			mutate: func(r *TrainingRound) {
				r.SubmittedBy = "HospitalOrg2MSP"
			},
		},
		{
			name: "blank submitter",
			mutate: func(r *TrainingRound) {
				r.SubmittedBy = " "
			},
		},
		{
			name: "invalid epsilon",
			mutate: func(r *TrainingRound) {
				r.Epsilon = 0
			},
		},
		{
			name: "invalid delta",
			mutate: func(r *TrainingRound) {
				r.Delta = 1
			},
		},
		{
			name: "caller not participant",
			mutate: func(r *TrainingRound) {
				r.Participants = []string{"HospitalOrg2MSP"}
				r.SubmittedBy = "HospitalOrg2MSP"
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			contract := &SmartContract{}
			_, stub := newTestContext("HospitalOrg1MSP")

			seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
			seedRegisteredHospital(t, stub, "HospitalOrg2MSP")

			round := TrainingRound{
				DocType:      "trainingRound",
				RoundID:      "register-model-negative-001",
				Participants: []string{"HospitalOrg1MSP"},
				Epsilon:      1,
				Delta:        0.00001,
				Mechanism:    "AnalyticGaussian",
				Status:       "RECORDED",
				SubmittedBy:  "HospitalOrg1MSP",
			}

			tt.mutate(&round)

			data, err := json.Marshal(round)
			if err != nil {
				t.Fatal(err)
			}

			stub.State["ROUND_"+round.RoundID] = data

			err = runMembershipTx(
				stub,
				"register-model-negative-001",
				"HospitalOrg1MSP",
				nil,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.RegisterModel(
						ctx,
						"invalid-model",
						"1.0.0",
						strings.Repeat("a", 64),
						"register-model-negative-001",
						1,
						0.00001,
					)
				},
			)

			if err == nil {
				t.Fatal("invalid training round was accepted")
			}

			if stub.State["MODEL_invalid-model_1.0.0"] != nil {
				t.Fatal("model state was written despite invalid training round")
			}
		})
	}
}

func TestRegisterModelRejectsNonFiniteParameters(t *testing.T) {
	tests := []struct {
		name    string
		epsilon float64
		delta   float64
	}{
		{"NaN epsilon", math.NaN(), 0.00001},
		{"infinite epsilon", math.Inf(1), 0.00001},
		{"NaN delta", 1, math.NaN()},
		{"infinite delta", 1, math.Inf(1)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			contract := &SmartContract{}
			_, stub := newTestContext("HospitalOrg1MSP")

			seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

			err := runMembershipTx(
				stub,
				"register-model-nonfinite-001",
				"HospitalOrg1MSP",
				nil,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.RegisterModel(
						ctx,
						"nonfinite-model",
						"1.0.0",
						strings.Repeat("a", 64),
						"nonexistent-round",
						tt.epsilon,
						tt.delta,
					)
				},
			)

			if err == nil {
				t.Fatal("non-finite privacy parameter was accepted")
			}

			if stub.State["MODEL_nonfinite-model_1.0.0"] != nil {
				t.Fatal("model state was written for non-finite parameters")
			}
		})
	}
}

func TestCreateTrainingRoundRejectsNonFiniteParameters(t *testing.T) {
	tests := []struct {
		name    string
		epsilon float64
		delta   float64
	}{
		{"NaN epsilon", math.NaN(), 0.00001},
		{"positive infinity epsilon", math.Inf(1), 0.00001},
		{"negative infinity epsilon", math.Inf(-1), 0.00001},
		{"NaN delta", 1, math.NaN()},
		{"positive infinity delta", 1, math.Inf(1)},
		{"negative infinity delta", 1, math.Inf(-1)},
	}

	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, stub := newTestContext("HospitalOrg1MSP")
			seedRegisteredHospital(t, stub, "HospitalOrg1MSP")

			contract := &SmartContract{}
			roundID := fmt.Sprintf("non-finite-round-%d", i)

			err := runMembershipTx(
				stub,
				roundID,
				"HospitalOrg1MSP",
				nil,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.CreateTrainingRound(
						ctx,
						roundID,
						`["HospitalOrg1MSP"]`,
						tc.epsilon,
						tc.delta,
						"TEST_ONLY",
					)
				},
			)

			if err == nil {
				t.Fatal("expected non-finite privacy parameter to be rejected")
			}

			if stub.State["ROUND_"+roundID] != nil {
				t.Fatal("training round must not be written for non-finite parameters")
			}
		})
	}
}

// TestGetModelReadPaths covers existing, missing, and malformed model records.
func TestGetModelReadPaths(t *testing.T) {
	contract := &SmartContract{}

	t.Run("existing model", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["MODEL_model-a_v1"] = []byte(`{"docType":"model","modelId":"model-a","version":"v1","artifactHash":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}`)

		got, err := contract.GetModel(ctx, "model-a", "v1")
		if err != nil {
			t.Fatalf("GetModel returned error: %v", err)
		}
		if got.ModelID != "model-a" || got.Version != "v1" {
			t.Fatalf("unexpected model record: %+v", got)
		}
	})

	t.Run("missing model", func(t *testing.T) {
		ctx, _ := newTestContext("HospitalOrg1MSP")
		if _, err := contract.GetModel(ctx, "missing", "v1"); err == nil {
			t.Fatal("expected missing model error")
		}
	})

	t.Run("malformed JSON", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["MODEL_model-a_v1"] = []byte(`{"modelId":`)
		if _, err := contract.GetModel(ctx, "model-a", "v1"); err == nil {
			t.Fatal("expected malformed JSON error")
		}
	})
}

// TestVerifyModelReadPaths covers hash match, mismatch, and invalid candidate hash.
func TestVerifyModelReadPaths(t *testing.T) {
	contract := &SmartContract{}
	const storedHash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

	ctx, stub := newTestContext("HospitalOrg1MSP")
	stub.State["MODEL_model-a_v1"] = []byte(`{"docType":"model","modelId":"model-a","version":"v1","artifactHash":"` + storedHash + `"}`)

	t.Run("matching hash", func(t *testing.T) {
		got, err := contract.VerifyModel(ctx, "model-a", "v1", storedHash)
		if err != nil {
			t.Fatalf("VerifyModel returned error: %v", err)
		}
		if !got {
			t.Fatal("expected matching hash to verify")
		}
	})

	t.Run("valid but mismatching hash", func(t *testing.T) {
		got, err := contract.VerifyModel(ctx, "model-a", "v1", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
		if err != nil {
			t.Fatalf("VerifyModel returned error: %v", err)
		}
		if got {
			t.Fatal("expected mismatching hash not to verify")
		}
	})

	t.Run("invalid candidate hash", func(t *testing.T) {
		if _, err := contract.VerifyModel(ctx, "model-a", "v1", "not-a-sha256"); err == nil {
			t.Fatal("expected invalid candidate hash error")
		}
	})
}

// TestGetTrainingRoundReadPaths covers existing, missing, and malformed records.
func TestGetTrainingRoundReadPaths(t *testing.T) {
	contract := &SmartContract{}

	t.Run("existing round", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["ROUND_round-a"] = []byte(`{"docType":"trainingRound","roundId":"round-a","participants":["HospitalOrg1MSP"],"epsilon":1,"delta":0.00001,"mechanism":"test","status":"RECORDED"}`)

		got, err := contract.GetTrainingRound(ctx, "round-a")
		if err != nil {
			t.Fatalf("GetTrainingRound returned error: %v", err)
		}
		if got.RoundID != "round-a" || got.Status != "RECORDED" {
			t.Fatalf("unexpected training round: %+v", got)
		}
	})

	t.Run("missing round", func(t *testing.T) {
		ctx, _ := newTestContext("HospitalOrg1MSP")
		if _, err := contract.GetTrainingRound(ctx, "missing"); err == nil {
			t.Fatal("expected missing round error")
		}
	})

	t.Run("malformed JSON", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["ROUND_round-a"] = []byte(`{"roundId":`)
		if _, err := contract.GetTrainingRound(ctx, "round-a"); err == nil {
			t.Fatal("expected malformed JSON error")
		}
	})
}

// TestGetHospitalReadPaths covers existing, missing, and malformed records.
func TestGetHospitalReadPaths(t *testing.T) {
	contract := &SmartContract{}

	t.Run("existing hospital", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["HOSPITAL_HospitalOrg1MSP"] = []byte(`{"docType":"hospital","hospitalId":"HospitalOrg1MSP","name":"Test Hospital","mspId":"HospitalOrg1MSP"}`)

		got, err := contract.GetHospital(ctx, "HospitalOrg1MSP")
		if err != nil {
			t.Fatalf("GetHospital returned error: %v", err)
		}
		if got.MSPID != "HospitalOrg1MSP" || got.Name != "Test Hospital" {
			t.Fatalf("unexpected hospital: %+v", got)
		}
	})

	t.Run("missing hospital", func(t *testing.T) {
		ctx, _ := newTestContext("HospitalOrg1MSP")
		if _, err := contract.GetHospital(ctx, "missing"); err == nil {
			t.Fatal("expected missing hospital error")
		}
	})

	t.Run("malformed JSON", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State["HOSPITAL_HospitalOrg1MSP"] = []byte(`{"hospitalId":`)
		if _, err := contract.GetHospital(ctx, "HospitalOrg1MSP"); err == nil {
			t.Fatal("expected malformed JSON error")
		}
	})
}

func TestRequestMembershipRejectsExistingHospitalAndDuplicateRequest(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"

	t.Run("already registered hospital", func(t *testing.T) {
		stub := shimtest.NewMockStub("membership-test", nil)
		seedRegisteredHospital(t, stub, applicant)

		err := runMembershipTx(stub, "request-existing-hospital",
			applicant, []string{"admin"},
			func(ctx contractapi.TransactionContextInterface) error {
				return contract.RequestMembership(ctx, applicant, "Existing Hospital")
			})
		if err == nil {
			t.Fatal("already registered hospital was allowed to request membership")
		}
		if stub.State[membershipKey(applicant)] != nil {
			t.Fatal("request was written for an already registered hospital")
		}
	})

	t.Run("duplicate request", func(t *testing.T) {
		stub := shimtest.NewMockStub("membership-test", nil)
		seedMembershipRequest(t, stub, applicant, nil)

		err := runMembershipTx(stub, "request-duplicate",
			applicant, []string{"admin"},
			func(ctx contractapi.TransactionContextInterface) error {
				return contract.RequestMembership(ctx, applicant, "Duplicate Hospital")
			})
		if err == nil {
			t.Fatal("duplicate membership request was accepted")
		}

		request := readMembershipRequest(t, stub, applicant)
		if request.Name != "Applicant Hospital" || request.Status != membershipPending {
			t.Fatalf("existing request was unexpectedly modified: %+v", request)
		}
	})
}

func TestMembershipActivationRejectsDuplicateApprovalsForQuorum(t *testing.T) {
	contract := &SmartContract{}
	applicant := "HospitalOrg5MSP"
	stub := shimtest.NewMockStub("membership-test", nil)

	seedRegisteredHospital(t, stub, "HospitalOrg1MSP")
	seedRegisteredHospital(t, stub, "HospitalOrg2MSP")

	// Two entries from one organization are only one distinct approval.
	seedMembershipRequest(t, stub, applicant,
		[]string{"HospitalOrg1MSP", "HospitalOrg1MSP"})

	err := runMembershipTx(stub, "duplicate-approval-quorum",
		"HospitalOrg1MSP", []string{"admin"},
		func(ctx contractapi.TransactionContextInterface) error {
			return contract.ActivateMembership(ctx, applicant)
		})
	if err == nil {
		t.Fatal("duplicate approval entries incorrectly satisfied membership quorum")
	}
	if !strings.Contains(err.Error(), "insufficient membership approvals") {
		t.Fatalf("expected insufficient quorum error, got: %v", err)
	}
	if stub.State["HOSPITAL_"+applicant] != nil {
		t.Fatal("hospital record was created without distinct approval quorum")
	}
}

// TestGetMembershipRequestReadPaths covers existing, missing, and malformed records.

func TestSortedMembershipApprovalsDeterministicOrder(t *testing.T) {
	approvals := map[string]bool{
		"HospitalOrg3MSP": true,
		"HospitalOrg1MSP": true,
		"HospitalOrg2MSP": true,
	}

	got := sortedMembershipApprovals(approvals)
	want := []string{
		"HospitalOrg1MSP",
		"HospitalOrg2MSP",
		"HospitalOrg3MSP",
	}

	if len(got) != len(want) {
		t.Fatalf("unexpected result length: got %d, want %d", len(got), len(want))
	}

	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("unexpected sorted approvals: got %v, want %v", got, want)
		}
	}

	empty := sortedMembershipApprovals(map[string]bool{})
	if len(empty) != 0 {
		t.Fatalf("expected empty result, got %v", empty)
	}
}

func TestGetMembershipRequestReadPaths(t *testing.T) {
	contract := &SmartContract{}

	t.Run("existing request", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		seedMembershipRequest(t, stub, "HospitalOrg5MSP", []string{"HospitalOrg1MSP", "HospitalOrg2MSP"})

		got, err := contract.GetMembershipRequest(ctx, "HospitalOrg5MSP")
		if err != nil {
			t.Fatalf("GetMembershipRequest returned error: %v", err)
		}
		if got.MSPID != "HospitalOrg5MSP" || got.Status != membershipPending {
			t.Fatalf("unexpected membership request: %+v", got)
		}
	})

	t.Run("missing request", func(t *testing.T) {
		ctx, _ := newTestContext("HospitalOrg1MSP")
		if _, err := contract.GetMembershipRequest(ctx, "HospitalOrg5MSP"); err == nil {
			t.Fatal("expected missing membership request error")
		}
	})

	t.Run("malformed JSON", func(t *testing.T) {
		ctx, stub := newTestContext("HospitalOrg1MSP")
		stub.State[membershipKey("HospitalOrg5MSP")] = []byte(`{"mspId":`)
		if _, err := contract.GetMembershipRequest(ctx, "HospitalOrg5MSP"); err == nil {
			t.Fatal("expected malformed JSON error")
		}
	})
}

// TestValidateSHA256ReadPaths checks a standard SHA-256 test vector and empty input.
func TestValidateSHA256ReadPaths(t *testing.T) {
	contract := &SmartContract{}
	ctx, _ := newTestContext("HospitalOrg1MSP")

	got, err := contract.ValidateSHA256(ctx, "hello")
	if err != nil {
		t.Fatalf("ValidateSHA256 returned error: %v", err)
	}
	const want = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
	if got != want {
		t.Fatalf("unexpected SHA-256 digest: got %s, want %s", got, want)
	}

	if _, err := contract.ValidateSHA256(ctx, ""); err == nil {
		t.Fatal("expected empty input to be rejected")
	}
}

// TestRegisterHospitalIsDisabled ensures direct registration cannot write ledger state.
func TestRegisterHospitalIsDisabled(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")

	err := contract.RegisterHospital(ctx, "HospitalOrg5MSP", "Unauthorized Hospital")
	if err == nil {
		t.Fatal("expected direct hospital registration to be disabled")
	}
	if !strings.Contains(err.Error(), "RequestMembership") {
		t.Fatalf("unexpected registration error: %v", err)
	}
	if stub.State["HOSPITAL_HospitalOrg5MSP"] != nil {
		t.Fatal("disabled RegisterHospital unexpectedly wrote a hospital record")
	}
}

type hospitalStateErrorStub struct {
	shim.ChaincodeStubInterface
	err error
}

func (s *hospitalStateErrorStub) GetState(string) ([]byte, error) {
	return nil, s.err
}

func TestValidateRegisteredHospitalRecordPropagatesGetStateError(t *testing.T) {
	ctx, stub := newTestContext("HospitalOrg1MSP")

	expectedErr := fmt.Errorf("simulated hospital state read failure")
	ctx.SetStub(&hospitalStateErrorStub{
		ChaincodeStubInterface: stub,
		err:                    expectedErr,
	})

	err := validateRegisteredHospitalRecord(ctx, "HospitalOrg1MSP")
	if err != expectedErr {
		t.Fatalf("expected original GetState error %v, got %v", expectedErr, err)
	}
}

// TestGetHistoryRejectsUnsupportedKey checks the key allow-list without requiring
// MockStub to emulate Fabric's ledger history database.
func TestGetHistoryRejectsUnsupportedKey(t *testing.T) {
	contract := &SmartContract{}
	ctx, _ := newTestContext("HospitalOrg1MSP")

	if _, err := contract.GetHistory(ctx, "UNSUPPORTED_record"); err == nil {
		t.Fatal("expected unsupported history key to be rejected")
	}
}

type historyErrorStub struct {
	shim.ChaincodeStubInterface
	err error
}

func (s *historyErrorStub) GetHistoryForKey(string) (shim.HistoryQueryIteratorInterface, error) {
	return nil, s.err
}

func TestGetHistoryPropagatesIteratorError(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")

	expectedErr := fmt.Errorf("simulated history query failure")
	ctx.SetStub(&historyErrorStub{
		ChaincodeStubInterface: stub,
		err:                    expectedErr,
	})

	_, err := contract.GetHistory(ctx, "HOSPITAL_HospitalOrg1MSP")
	if err != expectedErr {
		t.Fatalf("expected original history query error %v, got %v", expectedErr, err)
	}
}

// historyTestIterator is a deterministic mock for Fabric history queries.
type historyTestIterator struct {
	entries []*queryresult.KeyModification
	index   int
	nextErr error
	closed  bool
}

func (it *historyTestIterator) HasNext() bool {
	return it.index < len(it.entries)
}

func (it *historyTestIterator) Next() (*queryresult.KeyModification, error) {
	if it.nextErr != nil {
		return nil, it.nextErr
	}
	if it.index >= len(it.entries) {
		return nil, fmt.Errorf("no more history entries")
	}
	entry := it.entries[it.index]
	it.index++
	return entry, nil
}

func (it *historyTestIterator) Close() error {
	it.closed = true
	return nil
}

type historyTestStub struct {
	shim.ChaincodeStubInterface
	iterator shim.HistoryQueryIteratorInterface
	err      error
}

func (s *historyTestStub) GetHistoryForKey(
	key string,
) (shim.HistoryQueryIteratorInterface, error) {
	if s.err != nil {
		return nil, s.err
	}
	return s.iterator, nil
}

func TestGetHistoryReturnsMultipleEntries(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")

	firstTime := time.Date(
		2026, time.December, 13, 10, 30, 0, 0,
		time.FixedZone("UTC+05:30", 19800),
	)
	secondTime := time.Date(
		2026, time.December, 13, 11, 0, 0, 0,
		time.UTC,
	)

	iterator := &historyTestIterator{
		entries: []*queryresult.KeyModification{
			{
				TxId:      "tx-history-001",
				Value:     []byte(`{"status":"ACTIVE"}`),
				Timestamp: timestamppb.New(firstTime),
				IsDelete:  false,
			},
			{
				TxId:      "tx-history-002",
				Value:     []byte(`{"status":"REVOKED"}`),
				Timestamp: timestamppb.New(secondTime),
				IsDelete:  true,
			},
		},
	}

	ctx.SetStub(&historyTestStub{
		ChaincodeStubInterface: stub,
		iterator:               iterator,
	})

	result, err := contract.GetHistory(ctx, "HOSPITAL_HospitalOrg1MSP")
	if err != nil {
		t.Fatalf("expected successful history retrieval, got: %v", err)
	}

	if len(result) != 2 {
		t.Fatalf("expected 2 history entries, got %d", len(result))
	}

	if result[0].TxID != "tx-history-001" {
		t.Errorf("unexpected first transaction ID: %s", result[0].TxID)
	}
	if result[0].Value != `{"status":"ACTIVE"}` {
		t.Errorf("unexpected first history value: %s", result[0].Value)
	}
	if result[0].IsDelete {
		t.Error("expected first entry not to be a deletion")
	}

	expectedFirst := firstTime.UTC().Format(time.RFC3339Nano)
	if result[0].Timestamp != expectedFirst {
		t.Errorf("first timestamp: got %s, want %s",
			result[0].Timestamp, expectedFirst)
	}

	if result[1].TxID != "tx-history-002" {
		t.Errorf("unexpected second transaction ID: %s", result[1].TxID)
	}
	if result[1].Value != `{"status":"REVOKED"}` {
		t.Errorf("unexpected second history value: %s", result[1].Value)
	}
	if !result[1].IsDelete {
		t.Error("expected second entry to be marked as a deletion")
	}

	expectedSecond := secondTime.UTC().Format(time.RFC3339Nano)
	if result[1].Timestamp != expectedSecond {
		t.Errorf("second timestamp: got %s, want %s",
			result[1].Timestamp, expectedSecond)
	}

	if !iterator.closed {
		t.Error("expected history iterator to be closed")
	}
}

func TestGetHistoryReturnsEmptyResult(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")

	iterator := &historyTestIterator{
		entries: []*queryresult.KeyModification{},
	}

	ctx.SetStub(&historyTestStub{
		ChaincodeStubInterface: stub,
		iterator:               iterator,
	})

	result, err := contract.GetHistory(ctx, "ROUND_test-round")
	if err != nil {
		t.Fatalf("expected empty history without error, got: %v", err)
	}
	if len(result) != 0 {
		t.Fatalf("expected zero entries, got %d", len(result))
	}
	if !iterator.closed {
		t.Error("expected empty history iterator to be closed")
	}
}

func TestGetHistoryPropagatesNextError(t *testing.T) {
	contract := &SmartContract{}
	ctx, stub := newTestContext("HospitalOrg1MSP")

	expectedErr := fmt.Errorf("simulated history iterator failure")

	iterator := &historyTestIterator{
		entries: []*queryresult.KeyModification{
			{
				TxId:      "tx-history-error",
				Value:     []byte(`{"status":"ACTIVE"}`),
				Timestamp: timestamppb.Now(),
				IsDelete:  false,
			},
		},
		nextErr: expectedErr,
	}

	ctx.SetStub(&historyTestStub{
		ChaincodeStubInterface: stub,
		iterator:               iterator,
	})

	_, err := contract.GetHistory(ctx, "HOSPITAL_HospitalOrg1MSP")

	if err != expectedErr {
		t.Fatalf("expected iterator error %v, got %v", expectedErr, err)
	}
	if !iterator.closed {
		t.Error("expected iterator to be closed after Next error")
	}
}

func TestApproveMembershipRejectsRemainingInvalidCases(t *testing.T) {
	cases := []struct {
		name          string
		applicant     string
		caller        string
		ous           []string
		registered    bool
		request       bool
		malformedJSON bool
		status        string
	}{
		{
			name:       "empty applicant",
			applicant:  "",
			caller:     "HospitalOrg1MSP",
			registered: true,
		},
		{
			name:       "self approval",
			applicant:  "HospitalOrg1MSP",
			caller:     "HospitalOrg1MSP",
			registered: true,
		},
		{
			name:       "non admin caller",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"client"},
			registered: true,
			request:    true,
		},
		{
			name:      "unregistered approver",
			applicant: "HospitalOrg5MSP",
			caller:    "HospitalOrg3MSP",
			ous:       []string{"admin"},
			request:   true,
		},
		{
			name:       "missing membership request",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: true,
		},
		{
			name:          "malformed membership JSON",
			applicant:     "HospitalOrg5MSP",
			caller:        "HospitalOrg1MSP",
			ous:           []string{"admin"},
			registered:    true,
			request:       true,
			malformedJSON: true,
		},
		{
			name:       "request not pending",
			applicant:  "HospitalOrg5MSP",
			caller:     "HospitalOrg1MSP",
			ous:        []string{"admin"},
			registered: true,
			request:    true,
			status:     membershipActive,
		},
	}

	contract := &SmartContract{}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := shimtest.NewMockStub("membership-approval-test", nil)

			if tc.registered {
				seedRegisteredHospital(t, stub, tc.caller)
			}

			if tc.request {
				if tc.malformedJSON {
					stub.State[membershipKey(tc.applicant)] = []byte("{invalid-json")
				} else {
					status := tc.status
					if status == "" {
						status = membershipPending
					}

					request := MembershipRequest{
						DocType:    "membershipRequest",
						MSPID:      tc.applicant,
						HospitalID: tc.applicant,
						Name:       "Applicant Hospital",
						Status:     status,
					}

					data, err := json.Marshal(request)
					if err != nil {
						t.Fatal(err)
					}
					stub.State[membershipKey(tc.applicant)] = data
				}
			}

			err := runMembershipTx(
				stub,
				"approve-edge-"+tc.name,
				tc.caller,
				tc.ous,
				func(ctx contractapi.TransactionContextInterface) error {
					return contract.ApproveMembership(ctx, tc.applicant)
				},
			)

			if err == nil {
				t.Fatal("invalid approval request was accepted")
			}
		})
	}
}
