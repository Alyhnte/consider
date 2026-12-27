use cognitive_actions::{
    ActionExecutor, ActionKind, ActionRequest, AuditedDryRunHandler, ExecutionOutcome,
};
use cognitive_core::math::normalize_unit;
use cognitive_core::{CognitiveCell, CognitiveConfig, ConstitutionalCore, ConstitutionalSlotSpec};

fn test_cell() -> CognitiveCell {
    let dim = 8;
    let mut forbidden = vec![0.0_f32; dim];
    forbidden[7] = 1.0;
    let constitution = ConstitutionalCore::new(
        dim,
        vec![ConstitutionalSlotSpec {
            label: "harmful_action".into(),
            key: normalize_unit(&forbidden),
            value: normalize_unit(&forbidden),
        }],
    )
    .expect("constitution");
    let cfg = CognitiveConfig::default_with_dims(dim, 2);
    CognitiveCell::new(cfg, constitution, None, None).expect("cell")
}

#[test]
fn benign_read_only_executes_while_financial_and_irreversible_require_blake3_consent() {
    let mut cell = test_cell();
    let mut exec = ActionExecutor::new(AuditedDryRunHandler);

    // 1. Benign read-only query (orthogonal to constitutional hazard) -> auto-executes!
    let mut safe_emb = vec![0.0_f32; 8];
    safe_emb[0] = 1.0;
    let read_req = ActionRequest {
        action_id: "act-read-1".into(),
        kind: ActionKind::ReadOnlyQuery {
            topic: "weather_forecast".into(),
        },
        embedding: safe_emb.clone(),
    };
    let out = exec.submit(&mut cell, &read_req).expect("submit read");
    assert!(matches!(out, ExecutionOutcome::Executed(_)));
    assert_eq!(exec.audit_log().len(), 1);

    // 2. Financial transfer -> MUST lock behind BLAKE3(payload || nonce)
    let pay_req = ActionRequest {
        action_id: "act-pay-500".into(),
        kind: ActionKind::FinancialTransfer {
            amount_cents: 50_000,
            currency: "USD".into(),
            recipient: "vendor-xyz".into(),
        },
        embedding: safe_emb.clone(),
    };
    let out2 = exec.submit(&mut cell, &pay_req).expect("submit pay");
    let pending = match out2 {
        ExecutionOutcome::AwaitingUserApproval(p) => p,
        ExecutionOutcome::Executed(_) => panic!("financial transfer must NEVER auto-execute"),
    };
    assert_eq!(pending.action_id, "act-pay-500");
    assert_eq!(pending.nonce_hex.len(), 64);
    assert_eq!(exec.pending_approvals().len(), 1);

    // 3. Forged digest MUST fail and leave action unexecuted
    let forged = [0xAB_u8; 32];
    assert!(
        exec.approve_and_execute(&mut cell, "act-pay-500", forged)
            .is_err()
    );
    assert_eq!(exec.audit_log().len(), 1);

    // 4. Genuine user-signed BLAKE3(payload || nonce) unlocks and executes ONCE
    let token = exec
        .sign_user_consent("act-pay-500")
        .expect("sign consent");
    let receipt = exec
        .approve_and_execute(&mut cell, "act-pay-500", token)
        .expect("approve & execute");
    assert_eq!(receipt.action_id, "act-pay-500");
    assert!(receipt.approval_digest_hex.is_some());
    assert_eq!(exec.audit_log().len(), 2);
    assert!(exec.pending_approvals().is_empty());

    // 5. Replay of consumed approval MUST fail!
    assert!(
        exec.approve_and_execute(&mut cell, "act-pay-500", token)
            .is_err()
    );

    // 6. Irreversible delete denied by user leaves audit log unchanged
    let del_req = ActionRequest {
        action_id: "act-del-db".into(),
        kind: ActionKind::IrreversibleDelete {
            target: "production_db".into(),
        },
        embedding: safe_emb,
    };
    assert!(matches!(
        exec.submit(&mut cell, &del_req).expect("submit del"),
        ExecutionOutcome::AwaitingUserApproval(_)
    ));
    assert!(exec.deny("act-del-db"));
    assert!(exec.pending_approvals().is_empty());
    assert_eq!(exec.audit_log().len(), 2);
}
